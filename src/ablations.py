"""Reproducible feedforward, recurrent, CNN, and hybrid experiments.

Run ``python -m src.ablations --help``
"""

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import Input, Model, layers

from .data_preprocessing import (
    TRACKING_COLUMNS,
    backfield_split,
    load_weekly_data,
    preprocess_tracking_data,
)
from .scale import fit_sequence_scaler, transform_sequences
from .sequences import ACCELERATION_INDEX, FEATURE_NAMES, SPEED_INDEX, prepare_sequences
from .split import encoder, train_dev_test_split

MODEL_NAMES = ("mlp", "lstm", "image_cnn", "cnn_lstm", "cnn_lstm_attention")


def validity_mask(lengths, steps):
    lengths = np.asarray(lengths)
    if (
        lengths.ndim != 1
        or not np.issubdtype(lengths.dtype, np.integer)
        or np.any((lengths < 1) | (lengths > steps))
    ):
        raise ValueError("Lengths must be integers between 1 and steps.")
    return np.arange(steps)[None, :] < lengths[:, None]


def trajectory_images(X, lengths, *, extent, size=64):
    """Rasterize observed x/y paths with shared scale and snap-centered positions.

    No axes, text, route labels, future frames, or extra motion variables are drawn.
    The returned clipping fraction counts observed points outside the training
    extent. A binary image deliberately loses timing and traversal order.
    """
    if extent <= 0 or size < 8:
        raise ValueError("Use a positive extent and an image size of at least 8.")
    mask = validity_mask(lengths, X.shape[1])
    relative = X[:, :, :2] - X[:, :1, :2]
    if not np.isfinite(relative[mask]).all():
        raise ValueError("Observed coordinates must be finite.")
    clipped = np.any(np.abs(relative[mask]) > extent, axis=1).mean()
    images = np.zeros((len(X), size, size, 1), dtype=np.float32)
    for i, length in enumerate(lengths):
        pixels = np.clip(
            (relative[i, :length] / extent + 1) * (size - 1) / 2, 0, size - 1
        )
        # Equal yard-to-pixel scaling on both axes preserves route geometry.
        for start, end in zip(pixels, np.concatenate((pixels[1:], pixels[-1:]))):
            count = int(np.ceil(np.max(np.abs(end - start)))) + 1
            line = np.rint(np.linspace(start, end, count)).astype(int)
            images[i, size - 1 - line[:, 1], line[:, 0], 0] = 1
    return images, float(clipped)


@tf.keras.utils.register_keras_serializable(package="RouteNet")
class ApplyValidity(layers.Layer):
    """Prevent padded features from influencing a convolution or flattened MLP."""

    def call(self, inputs):
        values, valid = inputs
        return tf.where(valid[..., None], values, tf.zeros_like(values))


@tf.keras.utils.register_keras_serializable(package="RouteNet")
class ValidMaxPooling(layers.Layer):
    """Pool only observed timesteps, including when activations are negative."""

    def call(self, inputs):
        values, valid = inputs
        return tf.reduce_max(
            tf.where(valid[..., None], values, tf.cast(-1e9, values.dtype)), axis=1
        )


def build_ablation_model(
    kind,
    input_shape,
    n_classes,
    *,
    image_size=64,
    mlp_units=128,
    lstm_units=128,
    dense_units=64,
    conv_filters=64,
    kernel_size=3,
    dropout=0.4,
    sequence_dropout=0.2,
    conv_dropout=0.1,
):
    """Build fresh, uncompiled models with a single main classification head.

    LSTM and hybrid share the same recurrent/pooling/head settings.
    """
    if kind not in MODEL_NAMES:
        raise ValueError(f"Unknown model {kind!r}; choose from {MODEL_NAMES}.")
    if kind == "image_cnn":
        inputs = Input((image_size, image_size, 1), name="trajectory")
        x = layers.Conv2D(16, kernel_size, padding="same", activation="relu")(inputs)
        x = layers.MaxPooling2D()(x)
        x = layers.Conv2D(32, kernel_size, padding="same", activation="relu")(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Flatten()(x)
    else:
        tracking = Input(input_shape, name="tracking")
        valid = Input((input_shape[0],), dtype="bool", name="valid")
        inputs = {"tracking": tracking, "valid": valid}
        x = ApplyValidity()([tracking, valid])
        if kind == "mlp":
            x = layers.Flatten()(x)
            x = layers.Dense(mlp_units, activation="relu")(x)
        else:
            if kind.startswith("cnn_lstm"):
                x = layers.Conv1D(conv_filters, kernel_size, padding="same")(x)
                x = layers.BatchNormalization()(x, mask=valid)
                x = layers.Activation("relu")(x)
                x = layers.Dropout(conv_dropout)(x)
                x = ApplyValidity()([x, valid])
            x = layers.Bidirectional(layers.LSTM(lstm_units, return_sequences=True))(
                x, mask=valid
            )
            x = layers.Dropout(sequence_dropout)(x)
            if kind == "cnn_lstm_attention":
                attention = layers.MultiHeadAttention(num_heads=4, key_dim=64)(
                    x, x, attention_mask=valid[:, None, :]
                )
                x = layers.LayerNormalization()(x + attention)
            x = ValidMaxPooling()([x, valid])
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(n_classes, activation="softmax", name="route")(x)
    return Model(inputs=inputs, outputs=outputs, name=kind)


def load_samples(data_dir, weeks, group, steps):
    """Process weeks individually to avoid holding all raw tracking in memory."""
    arrays, labels, metadata = [], [], []
    for week in weeks:
        raw = load_weekly_data(data_dir, weeks=[week], usecols=TRACKING_COLUMNS)
        partitions = backfield_split(preprocess_tracking_data(raw))
        frame = partitions[0 if group == "wideout" else 1]
        X, Y, meta = prepare_sequences(frame, steps, return_metadata=True)
        arrays.append(X)
        labels.append(Y)
        metadata.append(meta)
        print(f"Week {week}: {len(X)} {group} sequences", flush=True)
    return (
        np.concatenate(arrays),
        np.concatenate(labels),
        pd.concat(metadata, ignore_index=True),
    )


def split_with_fixed_games(metadata, prior_manifest, *, random_state=42):
    """Preserve prior game assignments; allocate only new games about 80/10/10.

    All rows of previously seen games retain their original role, including rows
    excluded by quick-tuning sample caps. With fewer than ten new games, all new
    games join training; existing development/test games remain held out.
    """
    prior = (
        pd.read_csv(prior_manifest)
        if isinstance(prior_manifest, (str, Path))
        else prior_manifest.copy()
    )
    if prior.empty or not set(prior["partition"]) <= {"train", "dev", "test"}:
        raise ValueError(
            "Prior manifest must contain valid train/dev/test assignments."
        )
    if not prior.groupby("gameId")["partition"].nunique().eq(1).all():
        raise ValueError("A prior game appears in multiple partitions.")
    assignments = (
        prior.drop_duplicates("gameId").set_index("gameId")["partition"].to_dict()
    )
    games = metadata["gameId"].to_numpy()
    new_games = np.array([game for game in np.unique(games) if game not in assignments])
    new_games = np.random.default_rng(random_state).permutation(new_games)
    held_out = len(new_games) // 10
    for i, game in enumerate(new_games):
        assignments[game] = (
            "test" if i < held_out else "dev" if i < 2 * held_out else "train"
        )
    partitions = metadata["gameId"].map(assignments).to_numpy()
    indices = tuple(
        np.flatnonzero(partitions == name) for name in ("train", "test", "dev")
    )
    if any(len(index) == 0 for index in indices):
        raise ValueError(
            "The preserved split needs nonempty train, test, and development partitions."
        )
    return indices


def run_experiments(
    X,
    Y,
    metadata,
    output_dir,
    *,
    models=MODEL_NAMES[:4],
    seeds=(42, 43, 44),
    split_seed=42,
    epochs=35,
    batch_size=32,
    learning_rate=0.001,
    image_size=64,
    features="all",
    model_configs=None,
    split_manifest=None,
):
    """Train/evaluate matched runs; refuse to overwrite an existing experiment.

    Seeds change initialization/training order, not the game split. Epochs and
    hyperparameters are fixed before test evaluation; test scores never choose
    weights. Use a fresh output directory for a new configuration.
    """
    model_configs = {} if model_configs is None else model_configs
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    if (
        not models
        or len(set(models)) != len(models)
        or not set(models) <= set(MODEL_NAMES)
    ):
        raise ValueError("Supply distinct supported model names.")
    if not seeds or len(set(seeds)) != len(seeds) or epochs < 1 or batch_size < 1:
        raise ValueError(
            "Supply distinct seeds, positive epochs, and positive batch size."
        )
    if features not in ("all", "xy"):
        raise ValueError("features must be 'all' or 'xy'.")
    if len(X) != len(Y) or len(X) != len(metadata):
        raise ValueError("Sequences, labels, and metadata must align.")
    lengths = metadata["length"].to_numpy()
    valid = validity_mask(lengths, X.shape[1])
    Y_oh, label_encoder = encoder(Y, return_encoder=True)
    class_names = label_encoder.categories_[0].tolist()
    if split_manifest is None:
        train, _, test, _, dev, _ = train_dev_test_split(
            np.arange(len(X)),
            Y_oh,
            groups=metadata["gameId"].to_numpy(),
            random_state=split_seed,
        )
    else:
        train, test, dev = split_with_fixed_games(
            metadata, split_manifest, random_state=split_seed
        )
    if set(Y_oh[train].argmax(axis=1)) != set(range(len(class_names))):
        raise ValueError(
            "Training games do not contain every route class; review the split."
        )
    scaler = fit_sequence_scaler(
        X[train], SPEED_INDEX, ACCELERATION_INDEX, lengths=lengths[train]
    )
    scaled = transform_sequences(X, scaler).astype("float32")
    if features == "xy":
        scaled = scaled[:, :, :2]
    scaled[~valid] = 0
    extent = float(
        np.abs((X[train, :, :2] - X[train, :1, :2])[valid[train]]).max() * 1.05 + 0.5
    )
    images, clipping = trajectory_images(X, lengths, extent=extent, size=image_size)
    output_dir.mkdir(parents=True)
    manifest = metadata.copy()
    manifest["label"] = np.asarray(Y).ravel()
    manifest["partition"] = ""
    for name, indices in [("train", train), ("dev", dev), ("test", test)]:
        manifest.loc[indices, "partition"] = name
    manifest.to_csv(output_dir / "split_manifest.csv", index=False)
    np.savez(
        output_dir / "preprocessing.npz",
        mean=scaler.mean_,
        scale=scaler.scale_,
        classes=np.asarray(class_names),
        image_extent=extent,
    )
    config = dict(
        models=list(models),
        seeds=list(seeds),
        split_seed=split_seed,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        features=features,
        feature_names=list(FEATURE_NAMES if features == "all" else FEATURE_NAMES[:2]),
        steps=X.shape[1],
        image_size=image_size,
        image_extent=extent,
        image_clipping_fraction=clipping,
        tensorflow=tf.__version__,
        model_configs=model_configs,
        prior_split_manifest=None if split_manifest is None else str(split_manifest),
    )
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))
    rows = []
    for seed in seeds:
        for kind in models:
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            settings = model_configs.get(kind, {})
            model = build_ablation_model(
                kind,
                scaled.shape[1:],
                len(class_names),
                image_size=image_size,
                **settings.get("model_kwargs", {}),
            )
            model.compile(
                optimizer=tf.keras.optimizers.Adam(
                    settings.get("learning_rate", learning_rate)
                ),
                loss="categorical_crossentropy",
                metrics=["accuracy"],
            )

            def inputs(indices):
                return (
                    images[indices]
                    if kind == "image_cnn"
                    else {"tracking": scaled[indices], "valid": valid[indices]}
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
                    )
                ],
            )
            seconds = time.perf_counter() - started
            predicted = model.predict(inputs(test), verbose=0).argmax(axis=1)
            actual = Y_oh[test].argmax(axis=1)
            report = classification_report(
                actual,
                predicted,
                labels=np.arange(len(class_names)),
                target_names=class_names,
                zero_division=0,
                output_dict=True,
            )
            run_dir = output_dir / f"{kind}_seed{seed}"
            run_dir.mkdir()
            model.save(run_dir / "model.keras")
            (run_dir / "classification_report.json").write_text(
                json.dumps(report, indent=2)
            )
            (run_dir / "history.json").write_text(json.dumps(history.history, indent=2))
            matrix = confusion_matrix(
                actual, predicted, labels=np.arange(len(class_names))
            )
            pd.DataFrame(matrix, index=class_names, columns=class_names).to_csv(
                run_dir / "confusion_matrix.csv"
            )
            pd.DataFrame(
                {
                    "sample_index": test,
                    "true_route": np.asarray(class_names)[actual],
                    "predicted_route": np.asarray(class_names)[predicted],
                }
            ).to_csv(run_dir / "predictions.csv", index=False)
            rows.append(
                dict(
                    model=kind,
                    seed=seed,
                    accuracy=float(np.mean(actual == predicted)),
                    macro_f1=report["macro avg"]["f1-score"],
                    wheel_recall=report.get("WHEEL", {}).get("recall"),
                    wheel_precision=report.get("WHEEL", {}).get("precision"),
                    parameters=model.count_params(),
                    training_seconds=seconds,
                    epochs_run=len(history.history["loss"]),
                    best_epoch=int(np.argmin(history.history["val_loss"]) + 1),
                )
            )
            with (output_dir / "results.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    results = pd.DataFrame(rows)
    summary = results.groupby("model")[["accuracy", "macro_f1"]].agg(["mean", "std"])
    summary.to_csv(output_dir / "summary.csv")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--group", choices=("wideout", "backfield"), default="wideout")
    parser.add_argument("--weeks", type=int, nargs="+", default=list(range(1, 18)))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument(
        "--model-config", type=Path, help="best_configs.json from quick tuning"
    )
    parser.add_argument(
        "--split-manifest", type=Path, help="Preserve prior tuning game assignments"
    )
    parser.add_argument("--features", choices=("all", "xy"), default="all")
    parser.add_argument(
        "--models", choices=MODEL_NAMES, nargs="+", default=list(MODEL_NAMES[:4])
    )
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output-dir already exists; choose a new experiment directory")
    if len(set(args.weeks)) != len(args.weeks):
        parser.error("weeks must not repeat")
    steps = (
        args.steps
        if args.steps is not None
        else (46 if args.group == "wideout" else 40)
    )
    if args.model_config is not None and args.split_manifest is None:
        args.split_manifest = args.model_config.parent / "split_manifest.csv"
    if args.split_manifest is not None and not args.split_manifest.is_file():
        parser.error(
            "Provide the original tuning split_manifest.csv beside the model config or via --split-manifest."
        )
    X, Y, metadata = load_samples(args.data_dir, args.weeks, args.group, steps)
    results = run_experiments(
        X,
        Y,
        metadata,
        args.output_dir,
        models=args.models,
        seeds=args.seeds,
        split_seed=args.split_seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        image_size=args.image_size,
        features=args.features,
        model_configs=None
        if args.model_config is None
        else json.loads(args.model_config.read_text()),
        split_manifest=args.split_manifest,
    )
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
