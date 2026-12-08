"""Reconcile pooled exports and compare the predeclared seed-42 runs."""

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

GROUP_CLASSES = {
    "wideout": [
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
    ],
    "backfield": ["ANGLE", "FLAT", "OUT", "SCREEN", "WHEEL"],
}


def report_frame(frame, column, labels):
    return classification_report(
        frame.label, frame[column], labels=labels, zero_division=0, output_dict=True
    )


def finalize(repo, output):
    comparisons = []
    group_results = []
    diagnostics = []
    for kind in ["mlp", "lstm"]:
        folder = output / f"pooled_{kind}_seed42"
        prediction = pd.read_csv(folder / "predictions.csv")
        config = json.loads((folder / "config.json").read_text())
        rows = pd.read_csv(folder / "results.csv")
        old_predictions = []
        for group in ["wideout", "backfield"]:
            baseline = repo / f"results/ablations/{group}_tuned"
            old = pd.read_csv(baseline / f"{kind}_seed42/predictions.csv")
            manifest = pd.read_csv(baseline / "split_manifest.csv")
            old = old.merge(
                manifest[["gameId", "playId", "nflId"]].assign(
                    sample_index=manifest.index
                ),
                on="sample_index",
                validate="one_to_one",
            )
            current = prediction.loc[prediction.receiver_group.eq(group)]
            paired = current.merge(
                old[["gameId", "playId", "nflId", "predicted_route"]].rename(
                    columns={"predicted_route": "separate_prediction"}
                ),
                on=["gameId", "playId", "nflId"],
                how="left",
                validate="one_to_one",
            )
            assert len(paired) == len(old) and paired.separate_prediction.notna().all()
            paired["separate_correct"] = paired.label.eq(paired.separate_prediction)
            paired["pooled_correct"] = paired.label.eq(paired.predicted_route)
            paired.to_csv(output / f"paired_{kind}_{group}.csv", index=False)
            old_predictions.append(paired)
        all_paired = pd.concat(old_predictions, ignore_index=True)
        for group in ["all", "wideout", "backfield"]:
            subset = (
                all_paired
                if group == "all"
                else all_paired.loc[all_paired.receiver_group.eq(group)]
            )
            labels = config["classes"] if group == "all" else GROUP_CLASSES[group]
            pooled = report_frame(subset, "predicted_route", labels)
            separate = report_frame(subset, "separate_prediction", labels)
            gated = report_frame(subset, "alignment_masked_prediction", labels)
            # Group reports use the group's label vocabulary; outside-group predictions
            # still count as errors. The full 12-class confusion matrices remain saved.
            pooled["accuracy"] = float(subset.pooled_correct.mean())
            (folder / f"classification_report_{group}.json").write_text(
                json.dumps(pooled, indent=2)
            )
            row = rows.loc[rows.evaluation_group.eq(group)].iloc[0]
            assert np.isclose(row.accuracy, pooled["accuracy"])
            assert np.isclose(row.macro_f1, pooled["macro avg"]["f1-score"])
            comparisons.append(
                dict(
                    model=kind,
                    evaluation_group=group,
                    observations=len(subset),
                    pooled_accuracy=pooled["accuracy"],
                    original_separate_accuracy=float(subset.separate_correct.mean()),
                    separate_minus_pooled_percentage_points=100
                    * (subset.separate_correct.mean() - pooled["accuracy"]),
                    pooled_macro_f1=pooled["macro avg"]["f1-score"],
                    original_separate_macro_f1=separate["macro avg"]["f1-score"],
                    original_separate_cap="46"
                    if group == "wideout"
                    else "40"
                    if group == "backfield"
                    else "46 wideout / 40 backfield",
                    pooled_cap=46,
                    seed=42,
                )
            )
            diagnostics.append(
                dict(
                    model=kind,
                    evaluation_group=group,
                    pooled_accuracy=pooled["accuracy"],
                    alignment_masked_accuracy=float(
                        subset.label.eq(subset.alignment_masked_prediction).mean()
                    ),
                    alignment_masked_macro_f1=gated["macro avg"]["f1-score"],
                    predictions_changed=int(
                        subset.predicted_route.ne(
                            subset.alignment_masked_prediction
                        ).sum()
                    ),
                    original_separate_accuracy=float(subset.separate_correct.mean()),
                )
            )
        group_results.append(rows)
    pd.concat(group_results).to_csv(output / "results.csv", index=False)
    pd.DataFrame(comparisons).to_csv(
        output / "comparison_to_original_seed42.csv", index=False
    )
    pd.DataFrame(diagnostics).to_csv(
        output / "fixed_alignment_mask_diagnostic.csv", index=False
    )
    print(pd.DataFrame(comparisons).to_string(index=False))
    print(pd.DataFrame(diagnostics).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    finalize(args.repo, args.output_dir)
