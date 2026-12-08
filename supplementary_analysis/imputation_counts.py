"""Count scored validation origins requiring median imputation."""

import argparse
from pathlib import Path

import pandas as pd

from helper_classes.model_contract import FEATURE_COLS


KEYS = ["metro", "week_start", "target_week_start"]


def read_weekly_rows(path, columns):
    rows = pd.read_parquet(path, columns=KEYS + columns)
    rows["metro"] = rows["metro"].astype("string")
    for column in ("week_start", "target_week_start"):
        rows[column] = pd.to_datetime(rows[column], errors="raise")
    if rows[KEYS].isna().any().any() or rows.duplicated(KEYS).any():
        raise ValueError(f"Missing or duplicate forecast keys in {path}")
    return rows


def imputation_counts(run_dir):
    scored = read_weekly_rows(run_dir / "eval" / "aligned_predictions.parquet", ["year_snap"])
    panel = read_weekly_rows(run_dir / "panel" / "weekly_panel.parquet", [*FEATURE_COLS, "n_reports"])

    # The evaluation year is the ISO year of the target week.
    target_year = scored["target_week_start"].dt.isocalendar().year
    if scored["year_snap"].isna().any() or not scored["year_snap"].eq(target_year).all():
        raise ValueError("Saved evaluation years disagree with the target weeks.")
    if set(scored["year_snap"]) != {2022, 2023, 2024}:
        raise ValueError("Expected validation years 2022 through 2024.")

    rows = scored.merge(panel, on=KEYS, how="left", validate="one_to_one", indicator=True)
    if rows["_merge"].ne("both").any():
        raise ValueError("Some scored origins are missing from the pre-imputation panel.")

    # Match numeric coercion immediately before fillna(median) in model_contract.
    features = rows[FEATURE_COLS].apply(pd.to_numeric, errors="coerce")
    rows["requires_imputation"] = features.isna().any(axis=1)
    # Match the exact preceding calendar week within the same CBSA.
    prior = panel[["metro", "week_start", "n_reports"]].copy()
    prior["week_start"] += pd.Timedelta(weeks=1)
    prior = prior.rename(columns={"n_reports": "prior_reports"})
    rows = rows.merge(prior, on=["metro", "week_start"], how="left", validate="one_to_one")
    if rows["prior_reports"].isna().any():
        raise ValueError("A previous calendar week is missing from the weekly grid.")
    rows["no_prior_reports"] = rows["prior_reports"].eq(0)
    rows["imputed_without_prior_reports"] = rows["requires_imputation"] & rows["no_prior_reports"]
    counts = rows.groupby("year_snap").agg(
        imputed_rows=("requires_imputation", "sum"), evaluated_rows=("requires_imputation", "size"),
        no_prior_reports=("no_prior_reports", "sum"),
        imputed_without_prior_reports=("imputed_without_prior_reports", "sum"),
    )
    counts.loc["Overall"] = counts.sum()
    counts["percent"] = 100 * counts["imputed_rows"] / counts["evaluated_rows"]
    return counts.rename_axis("year").reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Completed revision run")
    args = parser.parse_args()
    print(imputation_counts(args.run_dir).to_string(index=False, float_format="{:.2f}".format))
