"""diagnosis of  final predictions
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

KEYS = ["gameId", "playId", "nflId"]
SEEDS = (42, 43, 44)


def summarize(frame, columns):
    return (
        frame.groupby(columns, observed=True, dropna=False)
        .agg(
            observations=("error", "size"),
            error_rate=("error", "mean"),
            persistent_error_rate=("all_wrong", "mean"),
        )
        .reset_index()
    )


def bootstrap_games(frame, repetitions=5000, seed=20261207):
    """Percentile intervals from games, preserving paired model predictions.

    Seeds are averaged within each observation, not treated as extra test cases.
    This is an exploratory conditional uncertainty estimate, not new validation.
    """
    games = (
        frame.assign(difference=frame.lstm_error - frame.error)
        .groupby("gameId")
        .agg(
            n=("error", "size"),
            errors=("error", "sum"),
            difference=("difference", "sum"),
        )
    )
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(games), size=(repetitions, len(games)))
    n = games.n.to_numpy()[draws].sum(axis=1)
    accuracy = 1 - games.errors.to_numpy()[draws].sum(axis=1) / n
    delta = games.difference.to_numpy()[draws].sum(axis=1) / n
    return dict(
        games=len(games),
        repetitions=repetitions,
        accuracy=float(1 - frame.error.mean()),
        accuracy_interval=np.quantile(accuracy, [0.025, 0.975]).tolist(),
        hybrid_minus_lstm=float((frame.lstm_error - frame.error).mean()),
        paired_difference_interval=np.quantile(delta, [0.025, 0.975]).tolist(),
    )


def prediction_frame(repo, group):
    folder = repo / f"results/ablations/{group}_tuned"
    manifest = pd.read_csv(folder / "split_manifest.csv")
    test = manifest.loc[manifest.partition.eq("test")].copy()
    test["sample_index"] = test.index
    for kind in ["cnn_lstm", "lstm"]:
        for seed in SEEDS:
            prediction = pd.read_csv(folder / f"{kind}_seed{seed}/predictions.csv")
            test = test.merge(
                prediction.rename(columns={"predicted_route": f"{kind}_{seed}"}),
                on="sample_index",
                how="left",
                validate="one_to_one",
            )
            assert test.label.eq(test.true_route).all()
            test = test.drop(columns="true_route")
    test["error"] = np.column_stack(
        [test[f"cnn_lstm_{s}"].ne(test.label) for s in SEEDS]
    ).mean(axis=1)
    test["lstm_error"] = np.column_stack(
        [test[f"lstm_{s}"].ne(test.label) for s in SEEDS]
    ).mean(axis=1)
    test["all_wrong"] = test.error.eq(1)
    test["any_wrong"] = test.error.gt(0)
    test["prediction_disagreement"] = (
        test[[f"cnn_lstm_{s}" for s in SEEDS]].nunique(axis=1).gt(1)
    )
    seen = set(manifest.loc[manifest.partition.eq("train"), "nflId"])
    test["player_seen_in_training"] = test.nflId.isin(seen)
    frequencies = manifest.loc[manifest.partition.eq("train"), "label"].value_counts()
    test["training_class_count"] = test.label.map(frequencies)
    return test


def tracking_features(repo, tests):
    sys.path.insert(0, str(repo))
    from src.data_preprocessing import TRACKING_COLUMNS, preprocess_tracking_data

    test_games = set(pd.concat(list(tests.values())).gameId)
    features = {g: [] for g in tests}
    paths = {g: {} for g in tests}
    for week in range(1, 18):
        raw = pd.read_csv(repo / f"data/raw/week{week}.csv", usecols=TRACKING_COLUMNS)
        if not raw.gameId.isin(test_games).any():
            print(f"week {week}: no held-out games", flush=True)
            continue
        # Preserve the exact per-week preprocessing order used in training.
        tracking = preprocess_tracking_data(raw)
        tracking = tracking.loc[tracking.gameId.isin(test_games)]
        snaps = (
            tracking.loc[tracking.event.eq("ball_snap")]
            .groupby(KEYS[:2])
            .frameId.min()
            .rename("snap")
        )
        throws = tracking.loc[
            tracking.event.eq("pass_forward"), KEYS[:2] + ["frameId"]
        ].drop_duplicates()
        throws = throws.merge(snaps.reset_index(), on=KEYS[:2])
        throws = (
            throws.loc[throws.frameId.ge(throws.snap)]
            .groupby(KEYS[:2])
            .frameId.min()
            .rename("throw")
        )
        boundaries = pd.concat([snaps, throws], axis=1).dropna().reset_index()
        for group, test in tests.items():
            cap = 46 if group == "wideout" else 40
            target = tracking.merge(
                test[KEYS + ["sample_index", "length", "label"]],
                on=KEYS,
                how="inner",
                validate="many_to_one",
            )
            target = target.merge(boundaries, on=KEYS[:2], validate="many_to_one")
            target = target.loc[
                target.frameId.ge(target.snap) & target.frameId.le(target["throw"])
            ]
            target = (
                target.drop_duplicates()
                .sort_values("frameId")
                .groupby("sample_index", sort=True)
                .head(cap)
            )
            for index, rows in target.groupby("sample_index", sort=True):
                rows = rows.sort_values("frameId")
                first = rows.iloc[0]
                assert len(rows) == first.length, (
                    group,
                    index,
                    len(rows),
                    first.length,
                )
                assert rows.route.dropna().unique().tolist() == [first.label]
                assert rows.backfield_flag.eq(group == "backfield").all(), (
                    group,
                    index,
                    rows[
                        KEYS
                        + ["frameId", "backfield_flag", "position", "playDirection"]
                    ]
                    .head()
                    .to_dict("records"),
                )
                xy = rows[["x", "y"]].to_numpy()
                throw_frames = int(first["throw"] - first.snap + 1)
                features[group].append(
                    dict(
                        sample_index=index,
                        week=week,
                        position=first.position,
                        snap_x=float(xy[0, 0]),
                        snap_y=float(xy[0, 1]),
                        mean_speed=float(rows.s.mean()),
                        max_speed=float(rows.s.max()),
                        path_distance=float(
                            np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
                        ),
                        forward_displacement=float(xy[-1, 0] - xy[0, 0]),
                        lateral_displacement=float(xy[-1, 1] - xy[0, 1]),
                        max_lateral_displacement=float(
                            np.abs(xy[:, 1] - xy[0, 1]).max()
                        ),
                        throw_frames=throw_frames,
                        truncated_at_cap=bool(throw_frames > cap),
                        frame_gap=bool(np.any(np.diff(rows.frameId.to_numpy()) > 1)),
                        observed_span_frames=int(
                            rows.frameId.iloc[-1] - rows.frameId.iloc[0] + 1
                        ),
                    )
                )
                paths[group][int(index)] = xy
        print(
            f"week {week}: recovered {len(features['wideout'])} wideout / {len(features['backfield'])} backfield samples",
            flush=True,
        )
    return features, paths


def audit_snap_qb_ambiguity(repo, output_dir):
    """Check whether multiple QB-tagged players make the alignment rule ambiguous."""
    frames = {
        g: pd.read_csv(output_dir / g / "observations.csv")
        for g in ["wideout", "backfield"]
    }
    test = pd.concat(
        [x.assign(receiver_group=g) for g, x in frames.items()], ignore_index=True
    )
    test_games = set(test.gameId)
    rows = []
    columns = KEYS + ["frameId", "event", "position", "x", "y", "playDirection"]
    for week in range(1, 18):
        raw = pd.read_csv(repo / f"data/raw/week{week}.csv", usecols=columns)
        snaps = raw.loc[raw.gameId.isin(test_games) & raw.event.eq("ball_snap")].copy()
        if snaps.empty:
            continue
        first = snaps.groupby(KEYS[:2]).frameId.transform("min")
        snaps = snaps.loc[snaps.frameId.eq(first)].drop_duplicates(KEYS)
        left = snaps.playDirection.eq("left")
        snaps.loc[left, "x"] = 120 - snaps.loc[left, "x"]
        snaps.loc[left, "y"] = 53.3 - snaps.loc[left, "y"]
        for (game, play), snap in snaps.groupby(KEYS[:2]):
            qbs = snap.loc[snap.position.eq("QB")]
            if len(qbs) < 2:
                continue
            target = test.loc[test.gameId.eq(game) & test.playId.eq(play)]
            for obs in target.itertuples():
                player = snap.loc[snap.nflId.eq(obs.nflId)]
                if player.empty:
                    continue
                player = player.iloc[0]
                flags = (player.x < qbs.x + 0.5) & ((player.y - qbs.y).abs() < 3)
                assert (flags == (obs.receiver_group == "backfield")).any()
                rows.append(
                    dict(
                        receiver_group=obs.receiver_group,
                        sample_index=obs.sample_index,
                        gameId=game,
                        playId=play,
                        nflId=obs.nflId,
                        qbs_at_snap=len(qbs),
                        alignment_ambiguous=flags.nunique() > 1,
                    )
                )
    audit = pd.DataFrame(
        rows,
        columns=[
            "receiver_group",
            "sample_index",
            *KEYS,
            "qbs_at_snap",
            "alignment_ambiguous",
        ],
    )
    audit.to_csv(output_dir / "multi_qb_alignment_audit.csv", index=False)
    for group, frame in frames.items():
        subset = audit.loc[
            audit.receiver_group.eq(group),
            ["sample_index", "qbs_at_snap", "alignment_ambiguous"],
        ]
        frame = frame.merge(
            subset, on="sample_index", how="left", validate="one_to_one"
        )
        frame["alignment_ambiguous"] = frame.alignment_ambiguous.eq(True)
        frame.to_csv(output_dir / group / "observations.csv", index=False)
        summarize(frame, ["alignment_ambiguous"]).to_csv(
            output_dir / group / "by_alignment_ambiguity.csv", index=False
        )
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    if args.output_dir.exists():
        parser.error("Choose a new output directory.")
    args.output_dir.mkdir(parents=True)
    tests = {g: prediction_frame(repo, g) for g in ["wideout", "backfield"]}
    features, paths = tracking_features(repo, tests)
    summary = {}
    for group, test in tests.items():
        folder = args.output_dir / group
        folder.mkdir()
        frame = test.merge(
            pd.DataFrame(features[group]),
            on="sample_index",
            how="left",
            validate="one_to_one",
        )
        assert frame.position.notna().all(), group
        assert len(frame) == len(paths[group])
        frame["length_bin"] = pd.cut(
            frame.length, bins=[0, 20, 30, 46], labels=["1-20", "21-30", "31-cap"]
        )
        frame["speed_bin"] = pd.cut(
            frame.mean_speed,
            bins=[-np.inf, 2, 4, 6, np.inf],
            labels=["<=2", "2-4", "4-6", ">6"],
        )
        frame["forward_distance_bin"] = pd.cut(
            frame.forward_displacement,
            bins=[-np.inf, 5, 10, 20, np.inf],
            labels=["<=5", "5-10", "10-20", ">20"],
        )
        frame.to_csv(folder / "observations.csv", index=False)
        for name, columns in {
            "by_route": ["label"],
            "by_length": ["length_bin"],
            "by_route_and_length": ["label", "length_bin"],
            "by_position": ["position"],
            "by_route_and_position": ["label", "position"],
            "by_speed": ["speed_bin"],
            "by_route_and_speed": ["label", "speed_bin"],
            "by_truncation": ["truncated_at_cap"],
            "by_game": ["gameId"],
            "by_week": ["week"],
            "by_player_familiarity": ["player_seen_in_training"],
            "by_forward_distance": ["forward_distance_bin"],
        }.items():
            summarize(frame, columns).to_csv(folder / f"{name}.csv", index=False)
        long = pd.concat(
            [
                frame[["sample_index", "label", f"cnn_lstm_{s}"]]
                .rename(columns={f"cnn_lstm_{s}": "predicted"})
                .assign(seed=s)
                for s in SEEDS
            ]
        )
        pairs = (
            long.loc[long.label.ne(long.predicted)]
            .groupby(["label", "predicted"])
            .size()
            .rename("errors_across_seeds")
            .reset_index()
        )
        pairs["mean_errors_per_seed"] = pairs.errors_across_seeds / len(SEEDS)
        counts = frame.label.value_counts()
        pairs["fraction_of_true_class"] = pairs.errors_across_seeds / (
            len(SEEDS) * pairs.label.map(counts)
        )
        pairs.sort_values("errors_across_seeds", ascending=False).to_csv(
            folder / "confusion_pairs.csv", index=False
        )
        cap = 46 if group == "wideout" else 40
        trajectory = np.zeros((len(frame), cap, 2))
        for i, row in enumerate(frame.itertuples()):
            trajectory[i, : row.length] = paths[group][row.sample_index]
        np.savez_compressed(
            folder / "observed_trajectories.npz",
            xy=trajectory,
            sample_index=frame.sample_index.to_numpy(),
            lengths=frame.length.to_numpy(),
        )
        confidence = bootstrap_games(frame)
        summary[group] = dict(
            observations=len(frame),
            mean_error=float(frame.error.mean()),
            persistent_errors=int(frame.all_wrong.sum()),
            any_errors=int(frame.any_wrong.sum()),
            prediction_disagreement=int(frame.prediction_disagreement.sum()),
            frame_gap_samples=int(frame.frame_gap.sum()),
            bootstrap=confidence,
        )
        print(group, json.dumps(summary[group]), flush=True)
    audit_snap_qb_ambiguity(repo, args.output_dir)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.output_dir / "protocol.json").write_text(
        json.dumps(
            dict(
                seeds=list(SEEDS),
                model="cnn_lstm",
                comparison="lstm",
                bootstrap_repetitions=5000,
                bootstrap_seed=20261207,
                unit="unique player/play observation",
                error="mean error over three seeds",
                caveat="Post-hoc descriptive analysis of locked test predictions; no fitting, no new model selection. Bins and subgroups are exploratory; no causal claims or multiple-testing-adjusted significance claims.",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
