"""Refit XGBoost and lag-only logistic regression for a symptom-positive event."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score

from revision_pipeline.adapters import make_l2, make_xgb
from revision_pipeline.config import FEATURE_VIEWS, Settings
from revision_pipeline.contract import EVAL_YEARS
from revision_pipeline.data import KEYS, fold_frames, ml_design
from .pooled_ap import WeightedAP

YEARS = EVAL_YEARS
MODELS = ("XGBoost", "Lag-only", "Persistence", "Constant")
PAIRS = (("XGBoost", "Lag-only"), ("Lag-only", "Persistence"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def labels(rate, symptom_count, threshold):
    rate = np.asarray(rate, dtype=float)
    symptoms = np.asarray(symptom_count, dtype=float)
    require(rate.shape == symptoms.shape, 'Label inputs have different shapes')
    require(np.all(np.isfinite(rate)) and np.all(np.isfinite(symptoms)), 'Missing label input')
    require(np.all(symptoms >= 0) and np.all(symptoms == np.floor(symptoms)), 'Noninteger symptom count')
    old = (rate >= threshold).astype(int)
    new = (old.astype(bool) & (symptoms >= 1)).astype(int)
    return old, new


def attach_counts(origin, weekly, threshold):
    """Join raw origin rates and target report counts."""
    out = origin.copy()
    require(not out.duplicated(KEYS).any(), 'Duplicate origin keys')
    lookup = weekly[['metro', 'week_start', 'n_reports', 'sym_count', 'p_tilde']].copy()
    require(not lookup.duplicated(['metro', 'week_start']).any(), 'Duplicate weekly keys')
    out['_row_order'] = np.arange(len(out))
    target = lookup.rename(columns={'week_start': 'target_week_start', 'n_reports': 'n_target',
                                    'sym_count': 's_target', 'p_tilde': 'p_target'})
    out = out.merge(target, on=['metro', 'target_week_start'], how='left', validate='one_to_one', sort=False)
    raw_origin = lookup.rename(columns={'n_reports': 'n_origin_raw',
                                       'sym_count': 's_origin_raw', 'p_tilde': 'p_origin_raw'})
    out = out.merge(raw_origin, on=['metro', 'week_start'], how='left', validate='one_to_one', sort=False)
    out = out.sort_values('_row_order', kind='stable').drop(columns='_row_order').reset_index(drop=True)
    require(len(out) == len(origin), 'Target join changed row count')
    require(out[['n_target', 's_target', 'p_target']].notna().all().all(), 'Target count join missing values')
    require(out[['n_origin_raw', 's_origin_raw', 'p_origin_raw']].notna().all().all(), 'Origin count join missing values')
    require(np.allclose(out.p_origin_raw, (out.s_origin_raw + .5) / (out.n_origin_raw + 1), atol=1e-12, rtol=0), 'Origin smoothing mismatch')
    require((out['n_target'] > 0).all(), 'An eligible target has no reports')
    require((out['s_target'] <= out['n_target']).all(), 'Symptoms exceed reports')
    require(np.allclose(out.p_target, (out.s_target + .5) / (out.n_target + 1), atol=1e-12, rtol=0), 'Target smoothing mismatch')
    old, new = labels(out.p_target, out.s_target, threshold)
    require(np.array_equal(old, out.flu_label.to_numpy(dtype=int)), 'Original labels do not match target rates')
    out['old_y'] = old
    out['y_true'] = new
    n5 = out.n_target.to_numpy() >= 5
    require(np.array_equal(old[n5], new[n5]), 'Unexpected label change for n>=5')
    require((pd.to_datetime(out.target_week_start) - pd.to_datetime(out.week_start)).eq(pd.Timedelta(weeks=1)).all(), 'Not a one-week horizon')
    return out


def evaluate(table, B=2000, seed=20260901, progress=False):
    """Share CBSA draws across models within each year."""
    point, intervals, deltas = [], [], []
    rng = np.random.default_rng(seed)
    for population in ('ALL', 'n>=5'):
        frames, plans, cluster_ids, cluster_sizes = [], [], [], []
        pm = np.ones(len(table), dtype=bool) if population == 'ALL' else table.n_target.to_numpy() >= 5
        yearly_points = np.empty((len(YEARS), len(MODELS)))
        for i, year in enumerate(YEARS):
            f = table.loc[pm & (table.year == year)].reset_index(drop=True)
            require(len(f) > 0 and f.y_true.nunique() == 2, f'One-class/empty evaluation: {population}/{year}')
            ids, names = pd.factorize(f.metro, sort=True)
            frames.append(f)
            cluster_ids.append(ids)
            cluster_sizes.append(len(names))
            plans.append([WeightedAP(f.y_true.to_numpy(float), f[m].to_numpy(float)) for m in MODELS])
            prevalence = float(np.average(f.y_true, weights=f.weight))
            for j, model in enumerate(MODELS):
                ap = float(average_precision_score(f.y_true, f[model], sample_weight=f.weight))
                require(abs(plans[-1][j](f.weight) - ap) < 1e-12, 'Weighted AP differs from reference')
                yearly_points[i, j] = ap
                point.append({'population': population, 'year': year, 'model': model, 'AP': ap,
                              'rows': len(f), 'positives': int(f.y_true.sum()), 'weighted_prevalence': prevalence})
        reps = np.full((B, len(YEARS), len(MODELS)), np.nan)
        for b in range(B):
            for i, f in enumerate(frames):
                k = cluster_sizes[i]
                multiplicity = np.bincount(rng.integers(0, k, size=k), minlength=k)
                w = f.weight.to_numpy() * multiplicity[cluster_ids[i]]
                if not (0 < np.sum(w * f.y_true.to_numpy()) < w.sum()):
                    continue
                for j, plan in enumerate(plans[i]):
                    reps[b, i, j] = plan(w)
            if progress and (b+1) % 250 == 0:
                print(f'Bootstrap {population}: {b+1}/{B}', flush=True)
        for i, year in enumerate((*YEARS, 'fold_mean')):
            arr = reps[:, i, :] if i < len(YEARS) else np.mean(reps, axis=1)
            pt = yearly_points[i] if i < len(YEARS) else np.mean(yearly_points, axis=0)
            for j, model in enumerate(MODELS):
                valid = arr[np.isfinite(arr[:, j]), j]
                require(len(valid) > 0, 'No valid bootstrap replicates')
                lo, hi = np.quantile(valid, [.025, .975])
                intervals.append({'population': population, 'year': year, 'model': model, 'AP': float(pt[j]),
                                  'ci_low': float(lo), 'ci_high': float(hi), 'valid_B': len(valid), 'requested_B': B})
            for a, b in PAIRS:
                ja, jb = MODELS.index(a), MODELS.index(b)
                values = arr[:, ja] - arr[:, jb]
                valid = values[np.isfinite(values)]
                require(len(valid) > 0, 'No valid paired replicates')
                lo, hi = np.quantile(valid, [.025, .975])
                deltas.append({'population': population, 'year': year, 'comparison': a+' minus '+b,
                               'delta_AP': float(pt[ja]-pt[jb]), 'ci_low': float(lo), 'ci_high': float(hi),
                               'valid_B': len(valid), 'requested_B': B})
    return pd.DataFrame(point), pd.DataFrame(intervals), pd.DataFrame(deltas)


def predictions(weekly, scored, settings):
    weekly = weekly.copy()
    weekly["metro"] = weekly.metro.astype(str)
    scored = scored.copy()
    scored["metro"] = scored.metro.astype(str)
    results = []
    for year in YEARS:
        frames = fold_frames(weekly, year, settings)
        full = ml_design(frames, FEATURE_VIEWS["full"], settings, metro_ohe=True)
        lag = ml_design(frames, FEATURE_VIEWS["lag_only"], settings, metro_ohe=False)
        require(full.train_origin[KEYS].equals(lag.train_origin[KEYS]), "Training keys differ")
        require(full.val_origin[KEYS].equals(lag.val_origin[KEYS]), "Evaluation keys differ")
        require(np.array_equal(full.wtr, lag.wtr), "Training weights differ")
        train = attach_counts(full.train_origin, weekly, frames.T0p9)
        val = attach_counts(full.val_origin, weekly, frames.T0p9)
        reference = scored.loc[scored.year_snap == year].sort_values(KEYS).reset_index(drop=True)
        sorted_val = val.sort_values(KEYS).reset_index(drop=True)
        require(sorted_val[KEYS].equals(reference[KEYS]), f"Evaluation keys differ in {year}")
        require(np.array_equal(reference.y_true, sorted_val.old_y), f"Original labels differ in {year}")
        require(np.allclose(reference.weight, sorted_val.weight, atol=1e-12, rtol=0), f"Weight mismatch in {year}")
        require((train.year_snap < year).all() and train.y_true.nunique() == 2, "Invalid training years or labels")
        xgb = make_xgb(settings).set_params(n_jobs=4)
        lag_only = make_l2(settings)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            xgb.fit(full.Xtr, train.y_true, sample_weight=full.wtr)
            lag_only.fit(lag.Xtr, train.y_true, sample_weight=lag.wtr)
        out = val[["metro", "y_true", "weight", "n_target"]].copy()
        out["year"] = year
        out["XGBoost"] = xgb.predict_proba(full.Xva)[:, 1]
        out["Lag-only"] = lag_only.predict_proba(lag.Xva)[:, 1]
        _, persistence = labels(val.p_origin_raw, val.s_origin_raw, frames.T0p9)
        out["Persistence"] = persistence.astype(float)
        out["Constant"] = np.average(train.y_true, weights=full.wtr)
        results.append(out)
    return pd.concat(results, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Completed revision run")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for aggregate CSVs")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists() or output.is_relative_to(args.run_dir.resolve()):
        parser.error("Choose a new output directory outside the input run")
    manifest = json.loads((args.run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    settings = Settings(**manifest["identity"]["settings"])
    weekly = pd.read_parquet(args.run_dir / "panel/weekly_panel.parquet")
    scored = pd.read_parquet(args.run_dir / "eval/aligned_predictions.parquet",
                             columns=KEYS + ["year_snap", "y_true", "weight"])
    table = predictions(weekly, scored, settings)
    points, intervals, paired = evaluate(table, progress=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / output.name
        folder.mkdir()
        points.to_csv(folder / "AP_by_year.csv", index=False)
        intervals.to_csv(folder / "AP_intervals.csv", index=False)
        paired.to_csv(folder / "paired_AP_differences.csv", index=False)
        folder.rename(output)


if __name__ == "__main__":
    main()
