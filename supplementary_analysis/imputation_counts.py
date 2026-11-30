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
    panel = read_weekly_rows(run_dir / "panel" / "weekly_panel.parquet", FEATURE_COLS)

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
    counts = rows.groupby("year_snap")["requires_imputation"].agg(
        imputed_rows="sum", evaluated_rows="size"
    )
    counts.loc["Overall"] = counts.sum()
    counts["percent"] = 100 * counts["imputed_rows"] / counts["evaluated_rows"]
    return counts.rename_axis("year").reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Completed revision run")
    args = parser.parse_args()
    print(imputation_counts(args.run_dir).to_string(index=False, float_format="{:.2f}".format))
