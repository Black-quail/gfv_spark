"""Pooled, exposure-weighted average precision and within-year CBSA bootstrap intervals."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from revision_pipeline.state import atomic_to_csv

SERIES = ("Primary/E3", "Primary/XGB", "Primary/TCN", "AdditionalFits/Lag-only")
FOLDS = (1, 2, 3)


class WeightedAP:
    """Pre-sort tied scores once for repeated weighted AP calculations."""

    def __init__(self, labels, scores):
        self.order = np.argsort(-scores, kind="stable")
        self.labels = labels[self.order]
        self.ends = np.r_[np.flatnonzero(np.diff(scores[self.order]) != 0), len(scores) - 1]

    def __call__(self, weights):
        weight = np.asarray(weights, dtype=float)[self.order]
        positives = np.cumsum(weight * self.labels)[self.ends]
        total = np.cumsum(weight)[self.ends]
        if not 0 < positives[-1] < total[-1]:
            return np.nan
        precision = np.divide(positives, total, out=np.zeros_like(total), where=total > 0)
        return float(np.sum(np.diff(np.r_[0., positives]) * precision) / positives[-1])


def pooled_intervals(table, series=SERIES, replicates=2000, seed=20260901):
    rng = np.random.default_rng(seed)
    rows = []
    for population in ("ALL", "n>=5"):
        subset = table if population == "ALL" else table.loc[table.n_target >= 5]
        labels = subset.y_true.to_numpy(dtype=float)
        weights = subset.weight.to_numpy(dtype=float)
        folds = subset.fold.to_numpy()
        if set(folds) != set(FOLDS) or subset.metro.isna().any():
            raise ValueError(f"Missing year or CBSA in {population}")
        if set(np.unique(labels)) != {0, 1} or not np.all(np.isfinite(weights) & (weights > 0)):
            raise ValueError(f"Invalid binary outcomes or evaluation weights in {population}")
        cluster_ids = np.empty(len(subset), dtype=int)
        draws = []
        offset = 0
        # Draw CBSAs within each year and pool the same replicate across years.
        for fold in FOLDS:
            mask = folds == fold
            metros, inverse = np.unique(subset.loc[mask, "metro"].astype(str), return_inverse=True)
            cluster_ids[mask] = inverse + offset
            counts = np.empty((replicates, len(metros)), dtype=np.int32)
            for i in range(replicates):
                counts[i] = np.bincount(rng.choice(len(metros), len(metros), replace=True), minlength=len(metros))
            draws.append(counts)
            offset += len(metros)
        counts = np.concatenate(draws, axis=1)
        for name in series:
            scores = subset[name].to_numpy(dtype=float)
            if not np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1)):
                raise ValueError(f"Invalid probabilities in {name}")
            ap = WeightedAP(labels, scores)
            point = average_precision_score(labels, scores, sample_weight=weights)
            if not np.isclose(ap(weights), point, rtol=0, atol=1e-12):
                raise ValueError("Weighted AP disagrees with the reference calculation")
            values = np.asarray([ap(weights * count[cluster_ids]) for count in counts])
            valid = values[np.isfinite(values)]
            if not len(valid):
                raise ValueError(f"No valid replicates in {population}")
            lo, hi = np.percentile(valid, [2.5, 97.5], method="linear")
            rows.append(dict(series_id=name, population=population, estimator="pooled", metric="AP",
                             plugin=point, ci_lo=lo, ci_hi=hi, B=replicates, seed=seed,
                             valid_replicates=len(valid), nan_replicates=replicates-len(valid), rows=len(subset)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="Aligned forecast Parquet file")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV")
    args = parser.parse_args()
    if args.output.resolve() == args.predictions.resolve():
        parser.error("Choose an output file separate from the predictions")
    table = pd.read_parquet(args.predictions, columns=["fold", "metro", "y_true", "weight", "n_target", *SERIES])
    atomic_to_csv(pooled_intervals(table), args.output)


if __name__ == "__main__":
    main()
