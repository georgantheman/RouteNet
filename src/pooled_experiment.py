"""Single-seed pooled FFN/LSTM experiment on the existing locked route cohort.

Keeps original game partitions and labels. Both receiver groups use 46 frames.
The wideout training recipe is reused without a new hyperparameter search.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from .ablations import build_ablation_model, validity_mask
from .data_preprocessing import TRACKING_COLUMNS, preprocess_tracking_data
from .scale import fit_sequence_scaler, transform_sequences
from .sequences import ACCELERATION_INDEX, SPEED_INDEX, prepare_sequences
from .split import encoder

KEYS = ["gameId", "playId", "nflId"]


def cohort(repo):
    parts = []
    for group in ["wideout", "backfield"]:
        frame = pd.read_csv(
            repo / f"results/ablations/{group}_tuned/split_manifest.csv"
        )
        frame["receiver_group"] = group
        frame["original_sample_index"] = frame.index
        frame["original_length"] = frame.pop("length")
        parts.append(frame)
    frame = pd.concat(parts, ignore_index=True)
    if frame.duplicated(KEYS).any():
        raise ValueError(
            "The original receiver cohorts overlap at the player/play level."
        )
    if not frame.groupby("gameId").partition.nunique().eq(1).all():
        raise ValueError("Game assignments differ between the original groups.")
    return frame


def rebuild_46_frame_data(repo, cache):
    """Reconstruct the same eligible player/plays using a common 46-frame cap."""
    cache = Path(cache)
    if cache.exists():
        data = np.load(cache / "sequences.npz")
        return data["X"], data["Y"], pd.read_csv(cache / "manifest.csv")
    reference = cohort(repo)
    arrays, labels, metadata = [], [], []
    for week in range(1, 18):
        raw = pd.read_csv(repo / f"data/raw/week{week}.csv", usecols=TRACKING_COLUMNS)
        processed = preprocess_tracking_data(raw)
        # Retain the original cohort, not a new route/position selection policy.
        selected = processed.merge(
            reference[KEYS], on=KEYS, how="inner", validate="many_to_one"
        )
        X, Y, meta = prepare_sequences(selected, 46, return_metadata=True)
        meta["label"] = Y.ravel()
        meta["week"] = week
        arrays.append(X)
        labels.append(Y)
        metadata.append(meta)
        print(f"Week {week}: {len(X)} pooled routes reconstructed", flush=True)
    X, Y = np.concatenate(arrays), np.concatenate(labels)
    meta = pd.concat(metadata, ignore_index=True)
    meta = meta.merge(
        reference.rename(columns={"label": "original_label"}),
        on=KEYS,
        how="left",
        validate="one_to_one",
    )
    assert len(meta) == len(reference)
    assert meta.partition.notna().all()
    assert meta.label.eq(meta.original_label).all()
    wide = meta.receiver_group.eq("wideout")
    assert meta.loc[wide, "length"].eq(meta.loc[wide, "original_length"]).all()
    short_back = ~wide & meta.original_length.lt(40)
    assert (
        meta.loc[short_back, "length"].eq(meta.loc[short_back, "original_length"]).all()
    )
    assert meta.length.between(1, 46).all()
    assert np.isfinite(X).all()
    cache.mkdir(parents=True)
    np.savez_compressed(cache / "sequences.npz", X=X, Y=Y.astype(str))
    meta.to_csv(cache / "manifest.csv", index=False)
    return X, Y, meta


def fit_one(kind, X, Y, meta, output, settings, *, seed=42, epochs=35, batch_size=32):
    """Fit once; export pooled and group-specific test performance."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    train = np.flatnonzero(meta.partition.eq("train"))
    dev = np.flatnonzero(meta.partition.eq("dev"))
    test = np.flatnonzero(meta.partition.eq("test"))
    valid = validity_mask(meta.length.to_numpy(), 46)
    Y_oh, vocabulary = encoder(Y, return_encoder=True)
    names = vocabulary.categories_[0].tolist()
    if set(Y_oh[train].argmax(axis=1)) != set(range(len(names))):
        raise ValueError("Training must contain all retained route labels.")
    scaler = fit_sequence_scaler(
        X[train], SPEED_INDEX, ACCELERATION_INDEX, lengths=meta.length.to_numpy()[train]
    )
    scaled = transform_sequences(X, scaler).astype("float32")
    scaled[~valid] = 0
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = build_ablation_model(kind, (46, 8), len(names), **settings["model_kwargs"])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(settings["learning_rate"]),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    def inputs(indices):
        return {"tracking": scaled[indices], "valid": valid[indices]}

    meta.to_csv(output / "split_manifest.csv", index=False)
    np.savez(
        output / "preprocessing.npz",
        mean=scaler.mean_,
        scale=scaler.scale_,
        classes=np.asarray(names),
    )
    config = dict(
        model=kind,
        seed=seed,
        frame_cap=46,
        classes=names,
        model_kwargs=settings["model_kwargs"],
        learning_rate=settings["learning_rate"],
        epochs=epochs,
        batch_size=batch_size,
        early_stopping_patience=5,
        parameters=model.count_params(),
        train=len(train),
        dev=len(dev),
        test=len(test),
        initialization="fresh",
        normalization="fit on real training frames only",
    )
    (output / "config.json").write_text(json.dumps(config, indent=2))
    print(
        f"START {output.name}: {model.count_params():,} parameters, {len(train)} train, {len(dev)} dev, {len(test)} test",
        flush=True,
    )
    started = time.perf_counter()
    history = model.fit(
        inputs(train),
        Y_oh[train],
        validation_data=(inputs(dev), Y_oh[dev]),
        epochs=epochs,
        batch_size=batch_size,
        verbose=2,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5, restore_best_weights=True
            ),
            tf.keras.callbacks.ModelCheckpoint(
                output / "best_checkpoint.keras",
                monitor="val_loss",
                save_best_only=True,
            ),
            tf.keras.callbacks.CSVLogger(output / "epoch_history.csv"),
        ],
    )
    elapsed = time.perf_counter() - started
    model.save(output / "model.keras")
    (output / "history.json").write_text(json.dumps(history.history, indent=2))
    probabilities = model.predict(inputs(test), batch_size=batch_size, verbose=0)
    predicted = probabilities.argmax(axis=1)
    actual = Y_oh[test].argmax(axis=1)
    predictions = meta.iloc[test][
        KEYS + ["receiver_group", "original_sample_index", "label", "length"]
    ].copy()
    predictions["predicted_route"] = np.asarray(names)[predicted]
    predictions["confidence"] = probabilities.max(axis=1)
    allowed_by_group = {
        "wideout": {
            "CORNER",
            "CROSS",
            "FLAT",
            "GO",
            "HITCH",
            "IN",
            "OUT",
            "POST",
            "SCREEN",
            "SLANT",
        },
        "backfield": {"ANGLE", "FLAT", "OUT", "SCREEN", "WHEEL"},
    }
    gated = predicted.copy()
    for group in meta.receiver_group.unique():
        mask = meta.iloc[test].receiver_group.eq(group).to_numpy()
        allowed = [i for i, name in enumerate(names) if name in allowed_by_group[group]]
        gated[mask] = np.asarray(allowed)[
            probabilities[mask][:, allowed].argmax(axis=1)
        ]
    predictions["alignment_masked_prediction"] = np.asarray(names)[gated]
    predictions.to_csv(output / "predictions.csv", index=False)
    np.savez_compressed(
        output / "probabilities.npz",
        probabilities=probabilities,
        classes=np.asarray(names),
    )
    rows = []
    for group in ["all", *sorted(meta.receiver_group.unique())]:
        mask = (
            np.ones(len(test), dtype=bool)
            if group == "all"
            else meta.iloc[test].receiver_group.eq(group).to_numpy()
        )
        relevant = (
            names
            if group == "all"
            else sorted(meta.iloc[test].loc[mask, "label"].unique())
        )
        report = classification_report(
            actual[mask],
            predicted[mask],
            labels=[names.index(name) for name in relevant],
            target_names=relevant,
            zero_division=0,
            output_dict=True,
        )
        (output / f"classification_report_{group}.json").write_text(
            json.dumps(report, indent=2)
        )
        cm = confusion_matrix(
            actual[mask], predicted[mask], labels=np.arange(len(names))
        )
        pd.DataFrame(cm, index=names, columns=names).to_csv(
            output / f"confusion_matrix_{group}.csv"
        )
        # Score macro F1 over this group's true label vocabulary, while retaining
        # cross-group wrong predictions as false negatives for their true classes.
        macro_f1 = float(np.mean([report[name]["f1-score"] for name in relevant]))
        rows.append(
            dict(
                model=kind,
                evaluation_group=group,
                seed=seed,
                observations=int(mask.sum()),
                accuracy=float(np.mean(actual[mask] == predicted[mask])),
                macro_f1=macro_f1,
                alignment_masked_accuracy=float(np.mean(gated[mask] == actual[mask])),
                wheel_recall=report.get("WHEEL", {}).get("recall")
                if group != "wideout"
                else None,
                wheel_precision=report.get("WHEEL", {}).get("precision")
                if group != "wideout"
                else None,
                parameters=model.count_params(),
                training_seconds=elapsed,
                epochs_run=len(history.history["loss"]),
                best_epoch=int(np.argmin(history.history["val_loss"]) + 1),
            )
        )
    pd.DataFrame(rows).to_csv(output / "results.csv", index=False)
    print(
        "FINISHED", output.name, pd.DataFrame(rows).to_string(index=False), flush=True
    )
    return pd.DataFrame(rows)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--matched-backfield-controls", action="store_true")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a fresh output directory.")
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    X, Y, meta = rebuild_46_frame_data(args.repo, args.cache_dir)
    config = json.loads(
        (args.repo / "results/ablations/wideout_tuned/config.json").read_text()
    )
    args.output_dir.mkdir(parents=True)
    protocol = dict(
        cohort="Same eligible player/play observations as original study",
        frame_cap=46,
        model_recipe="Wideout selected hyperparameters reused for pooled models and any matched controls",
        models=["mlp", "lstm"],
        seed=42,
        classes=sorted(np.unique(Y).tolist()),
        purpose="Post-hoc exploratory comparison; benefit of splitting is not assumed",
        test_limitations="Existing test results have already been inspected; no new independent confirmatory holdout.",
        original_backfield_confounds="40-frame cap; FFN dropout .2 and learning rate .0003 rather than pooled .4/.001",
        matched_backfield_controls=args.matched_backfield_controls,
        inference_diagnostic="Also evaluate a fixed alignment-based label mask on the same pooled probabilities; primary predictions remain unmasked.",
        capacity_limit="Two separate networks have a larger total parameter budget than one pooled network.",
    )
    (args.output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2))
    rows = []
    for kind in ["mlp", "lstm"]:
        rows.append(
            fit_one(
                kind,
                X,
                Y,
                meta,
                args.output_dir / f"pooled_{kind}_seed42",
                config["model_configs"][kind],
            )
        )
        pd.concat(rows).to_csv(args.output_dir / "results.csv", index=False)
    compare_original(args.repo, args.output_dir, rows)
    if args.matched_backfield_controls:
        mask = meta.receiver_group.eq("backfield").to_numpy()
        for kind in ["mlp", "lstm"]:
            fit_one(
                kind,
                X[mask],
                Y[mask],
                meta.loc[mask].reset_index(drop=True),
                args.output_dir / f"matched_backfield_{kind}_seed42",
                config["model_configs"][kind],
            )


if __name__ == "__main__":
    main()
