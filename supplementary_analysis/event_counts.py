"""Summarize threshold samples and eligible evaluation events (Supplementary Tables 2 and 3)."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from helper_classes import dataset_builder as du
from revision_pipeline.contract import EVAL_YEARS


def report_groups(counts):
    """Counts in the four positive report-volume groups used in both tables."""
    return {
        "one_report": int(counts.eq(1).sum()),
        "two_reports": int(counts.eq(2).sum()),
        "three_four_reports": int(counts.between(3, 4).sum()),
        "five_or_more_reports": int(counts.ge(5).sum()),
    }


def summarize(weekly, scored, policy):
    # Keep raw target counts: an observed zero and the zero-positive counterfactual
    # are different even when their smoothed rates reach the same threshold.
    keys = ["metro", "target_week_start"]
    target = weekly[["metro", "week_start", "n_reports", "sym_count"]].rename(
        columns={"week_start": "target_week_start", "n_reports": "reports", "sym_count": "positive_reports"}
    )
    events = scored.merge(target, on=keys, how="left", validate="one_to_one")
    if (events["reports"].isna().any() or not events["reports"].eq(events["n_target"]).all()
            or not events["reports"].gt(0).all()
            or not events["positive_reports"].between(0, events["reports"]).all()):
        raise ValueError("Evaluation target counts do not match the weekly panel.")
    raw_rate = (events["positive_reports"] + .5) / (events["reports"] + 1)
    if not raw_rate.ge(events["T0p9"]).eq(events["y_true"]).all():
        raise ValueError("The reconstructed primary event labels disagree with the saved labels.")
    if not events["year_snap"].eq(events["target_week_start"].dt.isocalendar().year).all():
        raise ValueError("Evaluation years do not match the target ISO years.")
    if set(events["year_snap"]) != set(EVAL_YEARS):
        raise ValueError("Missing or unexpected evaluation year.")

    thresholds, summaries = [], []
    for year in (EVAL_YEARS[0] - 1, *EVAL_YEARS):
        train = weekly.loc[weekly["year_snap"] < year]
        sample = du.threshold_sample(train, policy)
        threshold = du.compute_fold_T0p9(train, policy)
        counts = sample[keys].merge(target, on=keys, how="left", validate="one_to_one")["reports"]
        if not counts.gt(0).all():
            raise ValueError(f"Missing target-week report count in threshold sample for {year}.")
        groups = report_groups(counts)
        thresholds.append({
            "target_year": year, "first_threshold_year": int(sample["year_snap"].min()),
            "last_threshold_year": int(sample["year_snap"].max()), "cbsa_weeks": len(sample),
            "threshold": threshold, **groups,
            **{name + "_percent": 100 * count / len(sample) for name, count in groups.items()},
        })
        if year in EVAL_YEARS:
            fold = events.loc[events["year_snap"].eq(year)]
            if not fold["T0p9"].eq(threshold).all():
                raise ValueError(f"The threshold from earlier weeks differs from the saved threshold for {year}.")
            observed = fold.loc[fold["y_true"].eq(1)]
            regardless = (.5 / (observed["reports"] + 1)).ge(threshold)
            none_positive = observed["positive_reports"].eq(0)
            weights = observed["weight"]
            if observed.empty or not (np.isfinite(weights) & weights.gt(0)).all():
                raise ValueError(f"No events or invalid event weights in {year}.")
            summaries.append({
                "target_year": year, "all_events": len(observed), **report_groups(observed["reports"]),
                "events_regardless_of_symptoms": int(regardless.sum()),
                "regardless_of_symptoms_percent": 100 * regardless.mean(),
                "regardless_of_symptoms_weight_percent": 100 * weights[regardless].sum() / weights.sum(),
                "events_without_positive_report": int(none_positive.sum()),
                "without_positive_report_percent": 100 * none_positive.mean(),
            })
    return pd.DataFrame(thresholds), pd.DataFrame(summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists() or output.is_relative_to(args.run_dir.resolve()):
        parser.error("Choose a new output directory outside the input run.")
    manifest = json.loads((args.run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    settings = manifest["identity"]["settings"]
    weekly = pd.read_parquet(args.run_dir / "panel/weekly_panel.parquet", columns=[
        "metro", "week_start", "target_week_start", "year_snap", "weight", "n_reports", "sym_count", du.RATE_LEAD1_COL,
    ])
    scored = pd.read_parquet(args.run_dir / "eval/aligned_predictions.parquet", columns=[
        "metro", "target_week_start", "year_snap", "n_target", "y_true", "weight", "T0p9",
    ])
    thresholds, events = summarize(weekly, scored, du.ThresholdPolicy(settings["q_event"], settings["post_start_year"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / output.name
        folder.mkdir()
        thresholds.to_csv(folder / "threshold_samples.csv", index=False)
        events.to_csv(folder / "evaluation_events.csv", index=False)
        folder.rename(output)


if __name__ == "__main__":
    main()
