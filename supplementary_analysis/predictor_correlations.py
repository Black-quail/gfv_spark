"""Correlations among the eleven predictors in each training fold."""

import argparse
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from revision_pipeline.config import FEATURE_VIEWS, Settings
from revision_pipeline.contract import EVAL_YEARS
from revision_pipeline.data import KEYS, fold_frames, ml_design

PRECIP_PAIRS = tuple(itertools.combinations(("ppt_log_sum", "ppt_any", "wet_days"), 2))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def correlate(matrix, features, year):
    """Unweighted Pearson correlations for the numeric predictors."""
    require(matrix.shape[0] >= 2 and np.isfinite(matrix).all(), "Pearson input is too small or nonfinite")
    constant = np.all(matrix == matrix[0], axis=0)
    varying = matrix[:, ~constant]
    centered = varying - varying.mean(axis=0)
    normalized = centered / np.linalg.norm(centered, axis=0)
    r = np.full((len(features), len(features)), np.nan)
    r[np.ix_(~constant, ~constant)] = np.clip(normalized.T @ normalized, -1.0, 1.0)
    rows = []
    for i, j in itertools.combinations(range(len(features)), 2):
        constants = [features[k] for k in (i, j) if constant[k]]
        reason = "constant: " + ", ".join(constants) if constants else ""
        value = None if constants else float(r[i, j])
        require(value is None or np.isfinite(value), "Nonfinite r for a nonconstant pair")
        rows.append(dict(fold_year=year, n_training_rows=len(matrix), predictor_1=features[i],
                         predictor_2=features[j], pearson_r=value, undefined_reason=reason))
    return rows


def summarize(rows):
    """Select the precipitation pairs and the largest remaining absolute correlation."""
    precip, other = [], []
    for row in rows:
        pair = (row["predictor_1"], row["predictor_2"])
        (precip if pair in PRECIP_PAIRS else other).append(row)
    require(len(precip) == 3 and len(other) == 52, "Expected three precipitation and 52 other pairs")
    summary = [dict(summary_type="precipitation_pair", **row) for row in precip]
    defined = [row for row in other if row["pearson_r"] is not None]
    if not defined:
        summary.append(dict(summary_type="max_abs_other", fold_year=rows[0]["fold_year"],
                            n_training_rows=rows[0]["n_training_rows"], predictor_1="",
                            predictor_2="", pearson_r=None, undefined_reason="all 52 pairs undefined"))
        return summary
    maximum = max(abs(row["pearson_r"]) for row in defined)
    summary.extend(dict(summary_type="max_abs_other", **row)
                   for row in defined if abs(row["pearson_r"]) == maximum)
    return summary


def training_correlations(run_dir):
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    settings = Settings(**manifest["identity"]["settings"])
    weekly = pd.read_parquet(run_dir / "panel/weekly_panel.parquet")
    features = FEATURE_VIEWS["full"]
    pairs, summary = [], []
    for fold, year in enumerate(EVAL_YEARS, 1):
        frames = fold_frames(weekly, year, settings)
        design = ml_design(frames, features, settings, metro_ohe=True)
        train = design.train_origin
        filename = run_dir / "train_insample/AdditionalFits__XGB__full" / f"fold{fold}_{year}.parquet"
        saved = pd.read_parquet(filename, columns=KEYS + ["y_true", "weight"])
        if not train[KEYS].reset_index(drop=True).equals(saved[KEYS].reset_index(drop=True)):
            raise ValueError(f"Training origins differ in {year}")
        if not np.array_equal(design.ytr, saved.y_true) or not np.array_equal(design.wtr, saved.weight):
            raise ValueError(f"Training labels or weights differ in {year}")
        matrix = train.loc[:, list(features)].to_numpy(dtype=float)
        values = correlate(matrix, features, year)
        pairs.extend(values)
        summary.extend(summarize(values))
    return pd.DataFrame(pairs), pd.DataFrame(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for aggregate CSVs")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists() or output.is_relative_to(args.run_dir.resolve()):
        parser.error("Choose a new output directory outside the input run")
    pairs, summary = training_correlations(args.run_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / output.name
        folder.mkdir()
        pairs.to_csv(folder / "predictor_correlations.csv", index=False)
        summary.to_csv(folder / "predictor_correlation_summary.csv", index=False)
        folder.rename(output)


if __name__ == "__main__":
    main()
