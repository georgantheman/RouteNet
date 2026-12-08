"""Small CPU-friendly, validation-only searches for the four report architectures."""

import argparse
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from .ablations import (
    build_ablation_model,
    load_samples,
    trajectory_images,
    validity_mask,
)
from .scale import fit_sequence_scaler, transform_sequences
from .sequences import ACCELERATION_INDEX, SPEED_INDEX
from .split import encoder, train_dev_test_split


CAPACITY_PROFILES = {
    "mlp": {"mlp_units": 224},
    "lstm": {},
    "image_cnn": {"dense_units": 32},
    "cnn_lstm": {},
}


def trial_settings(kind):
    """Exactly four configurations per architecture; widths are not tuned."""
    if kind not in CAPACITY_PROFILES:
        raise ValueError(f"Unsupported tuning model: {kind}")
    settings = []
    for learning_rate, value in product(
        (0.001, 0.0003), (0.2, 0.4) if kind in ("mlp", "lstm") else (3, 5)
    ):
        kwargs = dict(CAPACITY_PROFILES[kind])
        if kind in ("mlp", "lstm"):
            kwargs["dropout"] = value
        else:
            kwargs.update(kernel_size=value, dropout=0.3)
        settings.append({"model_kwargs": kwargs, "learning_rate": learning_rate})
    return settings


def capped_indices(indices, labels, cap, seed):
    """Deterministically stratify a cap without mixing game partitions."""
    if cap < 1:
        raise ValueError("Sample caps must be positive.")
    if len(indices) <= cap:
        return indices
    selected, _ = train_test_split(
        indices, train_size=cap, random_state=seed, stratify=labels[indices]
    )
    return np.sort(selected)


def tune_group(
    X,
    Y,
    metadata,
    output_dir,
    *,
    epochs=10,
    train_cap=2000,
    dev_cap=600,
    batch_size=64,
    seed=42,
    image_size=64,
    models=tuple(CAPACITY_PROFILES),
):
    """Screen one initialization per configuration; never evaluate test samples."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output_dir}")
    if (
        epochs < 1
        or batch_size < 1
        or not models
        or not set(models) <= set(CAPACITY_PROFILES)
    ):
        raise ValueError("Use positive epochs/batch size and supported models.")
    Y_oh, labels_encoder = encoder(Y, return_encoder=True)
    classes = labels_encoder.categories_[0].tolist()
    labels = Y_oh.argmax(axis=1)
    train_all, _, test, _, dev_all, _ = train_dev_test_split(
        np.arange(len(X)), Y_oh, groups=metadata.gameId.to_numpy(), random_state=seed
    )
    train = capped_indices(train_all, labels, train_cap, seed)
    dev = capped_indices(dev_all, labels, dev_cap, seed)
    if set(labels[train]) != set(range(len(classes))):
        raise ValueError("Training subset lacks a route class; review sampling.")
    lengths = metadata.length.to_numpy()
    scaler = fit_sequence_scaler(
        X[train], SPEED_INDEX, ACCELERATION_INDEX, lengths=lengths[train]
    )
    sequence_inputs, image_inputs, clipping = {}, {}, {}
    valid_train = validity_mask(lengths[train], X.shape[1])
    extent = float(
        np.abs((X[train, :, :2] - X[train, :1, :2])[valid_train]).max() * 1.05 + 0.5
    )
    for name, indices in [("train", train), ("dev", dev)]:
        valid = validity_mask(lengths[indices], X.shape[1])
        tracking = transform_sequences(X[indices], scaler).astype("float32")
        tracking[~valid] = 0
        sequence_inputs[name] = {"tracking": tracking, "valid": valid}
        image_inputs[name], clipping[name] = trajectory_images(
            X[indices], lengths[indices], extent=extent, size=image_size
        )
    output_dir.mkdir(parents=True)
    manifest = metadata.copy()
    manifest["label"] = np.asarray(Y).ravel()
    manifest["partition"] = ""
    for name, indices in [("train", train_all), ("dev", dev_all), ("test", test)]:
        manifest.loc[indices, "partition"] = name
    manifest["used_for_tuning"] = False
    manifest.loc[np.concatenate((train, dev)), "used_for_tuning"] = True
    manifest.to_csv(output_dir / "split_manifest.csv", index=False)
    config = dict(
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        train_samples=len(train),
        dev_samples=len(dev),
        reserved_test_samples=len(test),
        capacity_profiles=CAPACITY_PROFILES,
        image_size=image_size,
        image_extent=extent,
        image_clipping_fraction=clipping,
        classes=classes,
        tensorflow=tf.__version__,
        selection="minimum validation categorical cross entropy",
        note="One-seed, capped-data screening only; test partition never evaluated.",
    )
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))
    np.savez(
        output_dir / "preprocessing.npz",
        mean=scaler.mean_,
        scale=scaler.scale_,
        classes=np.asarray(classes),
        image_extent=extent,
    )
    rows, winners = [], {}
    for kind in models:
        data = image_inputs if kind == "image_cnn" else sequence_inputs
        for trial, settings in enumerate(trial_settings(kind)):
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            model = build_ablation_model(
                kind,
                X.shape[1:],
                len(classes),
                image_size=image_size,
                **settings["model_kwargs"],
            )
            model.compile(
                optimizer=tf.keras.optimizers.Adam(settings["learning_rate"]),
                loss="categorical_crossentropy",
                metrics=["accuracy"],
            )
            trial_dir = output_dir / f"{kind}_trial{trial}"
            trial_dir.mkdir()
            print(
                f"START {output_dir.name} {kind} trial {trial}: {settings}, {model.count_params():,} parameters",
                flush=True,
            )
            started = time.perf_counter()
            history = model.fit(
                data["train"],
                Y_oh[train],
                validation_data=(data["dev"], Y_oh[dev]),
                epochs=epochs,
                batch_size=batch_size,
                verbose=2,
                callbacks=[
                    tf.keras.callbacks.EarlyStopping(
                        monitor="val_loss", patience=3, restore_best_weights=True
                    )
                ],
            )
            seconds = time.perf_counter() - started
            predicted = model.predict(
                data["dev"], batch_size=batch_size, verbose=0
            ).argmax(axis=1)
            report = classification_report(
                labels[dev],
                predicted,
                labels=np.arange(len(classes)),
                target_names=classes,
                zero_division=0,
                output_dict=True,
            )
            best_epoch = int(np.argmin(history.history["val_loss"]))
            row = dict(
                model=kind,
                trial=trial,
                parameters=model.count_params(),
                val_loss=float(history.history["val_loss"][best_epoch]),
                val_accuracy=float(np.mean(labels[dev] == predicted)),
                val_macro_f1=report["macro avg"]["f1-score"],
                val_wheel_recall=report.get("WHEEL", {}).get("recall"),
                val_wheel_precision=report.get("WHEEL", {}).get("precision"),
                best_epoch=best_epoch + 1,
                epochs_run=len(history.history["loss"]),
                seconds=seconds,
                learning_rate=settings["learning_rate"],
                model_kwargs=json.dumps(settings["model_kwargs"], sort_keys=True),
            )
            rows.append(row)
            (trial_dir / "history.json").write_text(
                json.dumps(history.history, indent=2)
            )
            (trial_dir / "validation_report.json").write_text(
                json.dumps(report, indent=2)
            )
            if kind not in winners or row["val_loss"] < winners[kind]["val_loss"]:
                winners[kind] = {**row, "settings": settings}
                model.save(output_dir / f"best_{kind}.keras")
            pd.DataFrame(rows).to_csv(output_dir / "trials.csv", index=False)
            pd.DataFrame(
                [
                    {k: v for k, v in row.items() if k != "settings"}
                    for row in winners.values()
                ]
            ).to_csv(output_dir / "best_trials.csv", index=False)
            (output_dir / "best_configs.json").write_text(
                json.dumps(
                    {kind: row["settings"] for kind, row in winners.items()}, indent=2
                )
            )
            print(
                f"DONE {kind} trial {trial}: val_loss={row['val_loss']:.4f}, val_accuracy={row['val_accuracy']:.3f}, seconds={seconds:.1f}",
                flush=True,
            )
            del model
    tf.keras.backend.clear_session()
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--weeks", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument(
        "--groups",
        choices=("wideout", "backfield"),
        nargs="+",
        default=["backfield", "wideout"],
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--train-cap", type=int, default=2000)
    parser.add_argument("--dev-cap", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new output directory.")
    if len(set(args.weeks)) != len(args.weeks) or len(set(args.groups)) != len(
        args.groups
    ):
        parser.error("Weeks and groups must not repeat.")
    # Use half the laptop's CPU cores and train one model at a time.
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "run.json").write_text(
        json.dumps(
            {
                **vars(args),
                "data_dir": str(args.data_dir),
                "output_dir": str(args.output_dir),
            },
            indent=2,
        )
    )
    for group in args.groups:
        steps = 46 if group == "wideout" else 40
        X, Y, metadata = load_samples(args.data_dir, args.weeks, group, steps)
        tune_group(
            X,
            Y,
            metadata,
            args.output_dir / group,
            epochs=args.epochs,
            train_cap=args.train_cap,
            dev_cap=args.dev_cap,
            batch_size=args.batch_size,
        )
        del X, Y, metadata


if __name__ == "__main__":
    main()
