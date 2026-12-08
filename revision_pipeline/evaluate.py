"""Compute weighted forecast metrics, paired intervals and precision–recall curves."""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

POPULATIONS = ("ALL", "n>=5")
ECE_BINS = 10

def ece_weighted(y, p, w, bins: int = ECE_BINS) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    tot = w.sum()
    out = 0.0
    for b in range(bins):
        m = idx == b
        if not m.any():
            continue
        ww = w[m].sum()
        if ww <= 0:
            continue
        out += ww / tot * abs((w[m] * y[m]).sum() / ww - (w[m] * p[m]).sum() / ww)
    return float(out)


def calibration_line(y, p, w) -> Tuple[float, float]:
    from sklearn.linear_model import LogisticRegression

    if len(np.unique(p)) < 10 or len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    eps = 1e-6
    z = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    try:
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        lr.fit(z.reshape(-1, 1), y.astype(int), sample_weight=w)
        return float(lr.intercept_[0]), float(lr.coef_[0][0])
    except Exception:
        return float("nan"), float("nan")


def discrete_metrics(y, p, w, thr) -> Dict[str, float]:
    """thr may be a scalar or a per-row array (pooled rows keep their fold's thr_B)."""
    thr = np.broadcast_to(np.asarray(thr, dtype=float), np.shape(p))
    if not np.all(np.isfinite(thr)):
        return dict.fromkeys(("Accuracy", "Precision", "Recall", "F1", "MCC", "alert_rate"), np.nan)
    yhat = (p >= thr).astype(int)
    yt = y.astype(int)
    tp = float(w[(yhat == 1) & (yt == 1)].sum())
    fp = float(w[(yhat == 1) & (yt == 0)].sum())
    fn = float(w[(yhat == 0) & (yt == 1)].sum())
    tn = float(w[(yhat == 0) & (yt == 0)].sum())
    tot = tp + fp + fn + tn
    acc = (tp + tn) / tot if tot > 0 else np.nan
    # A zero F1 denominator gives an undefined score.
    f1_den = 2 * tp + fp + fn
    f1 = (2 * tp / f1_den) if f1_den > 0 else np.nan
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / den) if den > 0 else np.nan
    return {"Accuracy": acc,
            "Precision": tp / (tp + fp) if tp + fp > 0 else np.nan,
            "Recall": tp / (tp + fn) if tp + fn > 0 else np.nan,
            "F1": f1, "MCC": mcc, "alert_rate": (tp + fp) / tot if tot > 0 else np.nan}


def core_metrics(y, p, w) -> Dict[str, float]:
    a, b = calibration_line(y, p, w)
    return {"AP": float(average_precision_score(y, p, sample_weight=w)),
            "AUROC": float(roc_auc_score(y, p, sample_weight=w)),
            "Brier": float(np.average((p - y) ** 2, weights=w)),
            "ECE": ece_weighted(y, p, w), "calib_intercept": a, "calib_slope": b}


def _mean_strict(x) -> float:
    """Equal-weight mean over folds; NaN if any fold value is NaN (no silent skipping)."""
    return float(np.asarray(x, dtype=float).mean())


METRIC_COLS = ["AP", "AUROC", "Brier", "ECE", "calib_intercept", "calib_slope", "Accuracy", "Precision", "Recall", "F1", "MCC", "alert_rate"]


def split_series_id(series_id: str) -> Tuple[str, str, str]:
    parts = series_id.split("/")
    source = parts[0]
    model = parts[1] if len(parts) > 1 else ""
    cond = "/".join(parts[2:]) if len(parts) > 2 else ""
    return source, model, cond


def population_mask(table: pd.DataFrame, pop: str) -> np.ndarray:
    if pop == "ALL":
        return np.ones(len(table), dtype=bool)
    if pop == "n>=5":
        return (table["n_target"].to_numpy() >= 5)
    raise ValueError(pop)


def compute_metrics(table: pd.DataFrame, series: Sequence[str], thresholds: Dict[str, Dict[int, float]],
                    folds: Sequence[int]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per-fold, fold-mean (equal year weights) and pooled metrics, plus cohort counts."""
    rows_f, rows_p, counts = [], [], []
    y_all = table["y_true"].to_numpy(dtype=float)
    w_all = table["weight"].to_numpy(dtype=float)
    f_all = table["fold"].to_numpy(dtype=int)
    for pop in POPULATIONS:
        pm = population_mask(table, pop)
        for f in folds:
            m = pm & (f_all == f)
            counts.append({"population": pop, "fold": int(f), "rows": int(m.sum()),
                           "positives": int(y_all[m].sum()), "cbsas": int(table.loc[m, "metro"].nunique()),
                           "prev_weighted": float(np.average(y_all[m], weights=w_all[m]))})
        for sid in series:
            src, model, cond = split_series_id(sid)
            p_all = table[sid].to_numpy(dtype=float)
            thr = thresholds.get(sid, {})
            for f in folds:
                m = pm & (f_all == f)
                y, p, w = y_all[m], p_all[m], w_all[m]
                rec = {"series_id": sid, "source_series": src, "model": model, "condition": cond,
                       "population": pop, "fold": int(f), "n_rows": int(m.sum()), "n_pos": int(y.sum()),
                       "n_cbsa": int(table.loc[m, "metro"].nunique()),
                       "prev_weighted": float(np.average(y, weights=w)), "thr_B": thr.get(int(f), np.nan)}
                rec.update(core_metrics(y, p, w))
                rec.update(discrete_metrics(y, p, w, thr.get(int(f))))
                rows_f.append(rec)
            m = pm & np.isin(f_all, list(folds))
            row_thr = np.array([thr.get(int(f), np.nan) for f in f_all[m]], dtype=float) if thr else None
            rec = {"series_id": sid, "source_series": src, "model": model, "condition": cond, "population": pop,
                   "estimator": "pooled", "n_rows": int(m.sum()), "n_pos": int(y_all[m].sum()),
                   "prev_weighted": float(np.average(y_all[m], weights=w_all[m]))}
            rec.update(core_metrics(y_all[m], p_all[m], w_all[m]))
            rec.update(discrete_metrics(y_all[m], p_all[m], w_all[m], row_thr))
            rows_p.append(rec)
    by_fold = pd.DataFrame(rows_f)
    fm = (by_fold.groupby(["series_id", "source_series", "model", "condition", "population"], sort=False)
          .agg({**{c: _mean_strict for c in METRIC_COLS}, "n_rows": "sum", "n_pos": "sum", "fold": "count"})
          .rename(columns={"fold": "n_folds"}).reset_index())
    fm.insert(5, "estimator", "fold_mean")
    return by_fold, fm, pd.DataFrame(rows_p), pd.DataFrame(counts)


def draw_indices(table: pd.DataFrame, folds: Sequence[int], B: int, seed: int) -> Dict[Tuple[str, int], List[np.ndarray]]:
    """Resample CBSAs by population and fold using shared draws for model pairs."""
    rng = np.random.default_rng(int(seed))
    f_all = table["fold"].to_numpy(dtype=int)
    metro = table["metro"].astype(str).to_numpy()
    out: Dict[Tuple[str, int], List[np.ndarray]] = {}
    for pop in POPULATIONS:
        pm = population_mask(table, pop)
        for f in folds:
            idx = np.flatnonzero(pm & (f_all == f))
            mets = metro[idx]
            uniq = np.unique(mets)
            pos = {u: idx[mets == u] for u in uniq}
            draws = []
            for _ in range(int(B)):
                pick = rng.choice(uniq, size=len(uniq), replace=True)
                draws.append(np.concatenate([pos[u] for u in pick]))
            out[(pop, int(f))] = draws
    return out


def bootstrap_ap(table: pd.DataFrame, series: Sequence[str], draws, folds: Sequence[int]) -> Dict[Tuple[str, str], np.ndarray]:
    """AP on every draw: returns {(pop, series): array[n_folds, B]} with NaN for one-class draws."""
    y_all = table["y_true"].to_numpy(dtype=float)
    w_all = table["weight"].to_numpy(dtype=float)
    P = {s: table[s].to_numpy(dtype=float) for s in series}
    out: Dict[Tuple[str, str], np.ndarray] = {}
    for pop in POPULATIONS:
        B = len(draws[(pop, int(folds[0]))])
        arr = {s: np.full((len(folds), B), np.nan) for s in series}
        for i, f in enumerate(folds):
            for b, sel in enumerate(draws[(pop, int(f))]):
                yy, ww = y_all[sel], w_all[sel]
                if yy.min() == yy.max():
                    continue
                for s in series:
                    arr[s][i, b] = average_precision_score(yy, P[s][sel], sample_weight=ww)
        for s in series:
            out[(pop, s)] = arr[s]
    return out


def _fold_mean_reps(a: np.ndarray) -> np.ndarray:
    """Replicate-wise mean over folds; a replicate with any one-class fold is NaN (excluded, counted)."""
    return np.where(np.isnan(a).any(axis=0), np.nan, a.mean(axis=0))


def _ci(v: np.ndarray) -> Tuple[float, float, int]:
    ok = v[np.isfinite(v)]
    nan_n = int(v.size - ok.size)
    if ok.size == 0:
        return float("nan"), float("nan"), nan_n
    return float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5)), nan_n


def marginal_ci(boot, by_fold: pd.DataFrame, fold_mean: pd.DataFrame, series: Sequence[str], folds: Sequence[int],
                B: int, seed: int) -> pd.DataFrame:
    rows = []
    for (pop, s), a in boot.items():
        src, model, cond = split_series_id(s)
        plug = float(fold_mean.loc[(fold_mean.series_id == s) & (fold_mean.population == pop), "AP"].iloc[0])
        lo, hi, nn = _ci(_fold_mean_reps(a))
        rows.append({"series_id": s, "source_series": src, "model": model, "condition": cond, "population": pop,
                     "estimator": "fold_mean", "fold": "mean", "metric": "AP", "plugin": plug, "ci_lo": lo,
                     "ci_hi": hi, "B": B, "seed": seed, "nan_replicates": nn})
        for i, f in enumerate(folds):
            plug_f = float(by_fold.loc[(by_fold.series_id == s) & (by_fold.population == pop) & (by_fold.fold == f), "AP"].iloc[0])
            lo, hi, nn = _ci(a[i])
            rows.append({"series_id": s, "source_series": src, "model": model, "condition": cond, "population": pop,
                         "estimator": "per_fold", "fold": str(int(f)), "metric": "AP", "plugin": plug_f, "ci_lo": lo,
                         "ci_hi": hi, "B": B, "seed": seed, "nan_replicates": nn})
    return pd.DataFrame(rows)


def paired_deltas(boot, by_fold: pd.DataFrame, fold_mean: pd.DataFrame, groups: Sequence[dict], folds: Sequence[int],
                  B: int, seed: int) -> pd.DataFrame:
    """delta = a - b on identical rows and identical draws, for the contract groups only."""
    rows = []

    def ap(s, pop, f=None):
        if f is None:
            return float(fold_mean.loc[(fold_mean.series_id == s) & (fold_mean.population == pop), "AP"].iloc[0])
        return float(by_fold.loc[(by_fold.series_id == s) & (by_fold.population == pop) & (by_fold.fold == f), "AP"].iloc[0])

    for g in groups:
        per_fold_pairs = {tuple(x.split(" - ")) for x in g.get("additional_per_fold", [])}
        for pop in g["population"]:
            for pr in g["pairs"]:
                a, b = pr["a"], pr["b"]
                d = boot[(pop, a)] - boot[(pop, b)]
                lo, hi, nn = _ci(_fold_mean_reps(d))
                plug = ap(a, pop) - ap(b, pop)
                rows.append({"group": g["id"], "model": a, "reference": b, "population": pop, "fold": "mean",
                             "estimator": "fold_mean", "delta_plugin": plug, "ci_lo": lo, "ci_hi": hi,
                             "excludes_zero": bool(lo > 0 or hi < 0), "B": B, "seed": seed, "nan_replicates": nn})
                if (a, b) in per_fold_pairs:
                    for i, f in enumerate(folds):
                        lo, hi, nn = _ci(d[i])
                        plug = ap(a, pop, f) - ap(b, pop, f)
                        rows.append({"group": g["id"], "model": a, "reference": b, "population": pop,
                                     "fold": str(int(f)), "estimator": "per_fold", "delta_plugin": plug,
                                     "ci_lo": lo, "ci_hi": hi, "excludes_zero": bool(lo > 0 or hi < 0),
                                     "B": B, "seed": seed, "nan_replicates": nn})
    return pd.DataFrame(rows)


def pr_figure(table: pd.DataFrame, lineup: Sequence[str], pop: str, folds: Sequence[int], path) -> List[dict]:
    """Pooled 2022-2024 PR step curves; legend AP from average_precision_score on the same rows."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = population_mask(table, pop) & np.isin(table["fold"].to_numpy(), list(folds))
    y = table.loc[m, "y_true"].to_numpy(dtype=float)
    w = table.loc[m, "weight"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    checks = []
    for sid in lineup:
        p = table.loc[m, sid].to_numpy(dtype=float)
        prec, rec, _ = precision_recall_curve(y, p, sample_weight=w)
        ap = float(average_precision_score(y, p, sample_weight=w))
        ax.step(rec, prec, where="post", label=f"{sid} (AP={ap:.3f})")
        checks.append({"series_id": sid, "population": pop, "estimator": "pooled", "legend_AP": ap,
                       "legend_label": f"AP={ap:.3f}"})
    pi = float(np.average(y, weights=w))
    ax.axhline(pi, linestyle="--", linewidth=1.0, color="grey", label=f"Weighted prevalence={pi:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return checks
