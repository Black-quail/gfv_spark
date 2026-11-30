"""Fit the comparison models and return held-out predictions."""
from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np
import pandas as pd

from helper_classes.model_contract import fold_prevalence_thresholds, pack_oof_from_weekly
from .config import FEATURE_VIEWS, Settings
from .contract import FOLD_OF_YEAR
from .data import fold_frames, ml_design


def _thr(train_oof: pd.DataFrame) -> float:
    thr = fold_prevalence_thresholds(train_oof)
    if len(thr) != 1:
        raise ValueError("Expected a single fold threshold")
    return float(next(iter(thr.values())))


def _ml_fit(weekly: pd.DataFrame, year: int, feature_cols: Sequence[str], settings: Settings, *, estimator,
            metro_ohe: bool) -> Dict[str, Any]:
    ff = fold_frames(weekly, year, settings)
    ds = ml_design(ff, feature_cols, settings, metro_ohe=metro_ohe)
    estimator.fit(ds.Xtr, ds.ytr, sample_weight=ds.wtr)
    p_tr = estimator.predict_proba(ds.Xtr)[:, 1]
    p_va = estimator.predict_proba(ds.Xva)[:, 1]
    fold = FOLD_OF_YEAR[int(year)]
    train_oof = pack_oof_from_weekly(ds.train_origin, p_tr, fold=fold, T0p9=ff.T0p9, tau=ds.tau_eff)
    val_oof = pack_oof_from_weekly(ds.val_origin, p_va, fold=fold, T0p9=ff.T0p9, tau=ds.tau_eff)
    return {"val_oof": val_oof, "train_oof": train_oof, "thr_B": _thr(train_oof), "design": ds, "T0p9": ff.T0p9}


def make_l2(settings: Settings):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(solver="lbfgs", l1_ratio=0.0, C=float(settings.l2["C"]),
                              max_iter=int(settings.l2["max_iter"]), random_state=int(settings.seed))


def make_xgb(settings: Settings):
    from xgboost import XGBClassifier

    x = settings.xgb

    return XGBClassifier(n_estimators=int(x["XGB_N_ESTIMATORS"]), max_depth=int(x["XGB_MAX_DEPTH"]),
                         learning_rate=float(x["XGB_LEARNING_RATE"]), subsample=float(x["XGB_SUBSAMPLE"]),
                         colsample_bytree=float(x["XGB_COLSAMPLE_BYTREE"]), reg_lambda=float(x["XGB_REG_LAMBDA"]),
                         reg_alpha=float(x["XGB_REG_ALPHA"]), min_child_weight=float(x["XGB_MIN_CHILD_WEIGHT"]),
                         gamma=float(x["XGB_GAMMA"]), random_state=int(settings.seed),
                         tree_method=str(x.get("XGB_TREE_METHOD", "hist")), objective="binary:logistic",
                         eval_metric="logloss")


def fit_lag_only(weekly: pd.DataFrame, year: int, settings: Settings) -> Dict[str, Any]:
    from helper_classes.model_engine import seed_all

    seed_all(int(settings.seed))
    est = make_l2(settings)
    out = _ml_fit(weekly, year, FEATURE_VIEWS["lag_only"], settings, estimator=est, metro_ohe=False)
    ds = out.pop("design")
    coef = float(est.coef_.ravel()[0])
    out["record"] = {"fold": FOLD_OF_YEAR[int(year)], "year": int(year), "coef": coef,
                     "intercept": float(est.intercept_.ravel()[0]), "mean": float(ds.mu["p_tilde"]),
                     "sd": float(ds.sd["p_tilde"]), "median_impute": float(ds.med["p_tilde"]),
                     "coef_sign": int(np.sign(coef)), "thr_B": out["thr_B"], "T0p9": out["T0p9"],
                     "n_iter": int(np.asarray(est.n_iter_).ravel()[0])}
    return out


def fit_xgb(weekly: pd.DataFrame, year: int, view: str, settings: Settings) -> Dict[str, Any]:
    from helper_classes.model_engine import seed_all

    seed_all(int(settings.seed))
    out = _ml_fit(weekly, year, FEATURE_VIEWS[view], settings, estimator=make_xgb(settings), metro_ohe=True)
    out.pop("design")
    out["record"] = {"fold": FOLD_OF_YEAR[int(year)], "year": int(year), "view": view,
                     "features": list(FEATURE_VIEWS[view]), "thr_B": out["thr_B"], "T0p9": out["T0p9"]}
    return out


def fit_tcn(weekly: pd.DataFrame, year: int, view: str, settings: Settings, *, run_epochs=None) -> Dict[str, Any]:
    from helper_classes import model_engine as me
    from .deep import fit_tcn_outer

    res = fit_tcn_outer(weekly, year, FEATURE_VIEWS[view], settings, run_epochs=run_epochs)
    dd = res["data"]
    fold = FOLD_OF_YEAR[int(year)]
    train_oof = me.pack_oof_from_meta(dd.train_meta, res["p_train"], fold=fold, T0p9=dd.T0p9, tau=dd.tau_eff)
    val_oof = me.pack_oof_from_meta(dd.val_meta, res["p_val"], fold=fold, T0p9=dd.T0p9, tau=dd.tau_eff)
    lrs = res["lrs"]
    thr_b = _thr(train_oof)
    return {"val_oof": val_oof, "train_oof": train_oof, "thr_B": thr_b, "T0p9": dd.T0p9,
            "record": {"fold": fold, "year": int(year), "view": view, "features": list(FEATURE_VIEWS[view]),
                       "schedule_epochs": res["schedule_epochs"], "run_epochs": res["run_epochs"],
                       "optimizer_steps": len(lrs), "lr_first": lrs[0] if lrs else None,
                       "lr_last": lrs[-1] if lrs else None, "thr_B": thr_b, "T0p9": dd.T0p9}}


def fit_tcn_inner(weekly: pd.DataFrame, year: int, settings: Settings) -> Dict[str, Any]:
    from .deep import fit_tcn_inner as _inner

    rec = _inner(weekly, year, FEATURE_VIEWS["full"], settings)
    rec.update({"fold": FOLD_OF_YEAR[int(year)], "year": int(year)})
    return {"record": rec}
