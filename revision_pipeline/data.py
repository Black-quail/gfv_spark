"""Prepare the weekly panel, fold weights and model inputs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse

from helper_classes import dataset_builder as du
from helper_classes.model_contract import (
    apply_impute_standardize,
    fit_impute_standardize,
    require_model_columns,
    weight_rule,
)
from .config import Settings
from .contract import ContractError

KEYS = ["metro", "week_start", "target_week_start"]


def apply_formula2_weights(weekly: pd.DataFrame, cap_q: float) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Scale capped report counts by their positive capped mean."""
    out = weekly.copy()
    n = pd.to_numeric(out["n_reports"], errors="raise").to_numpy(dtype=float)
    w = np.zeros_like(n, dtype=float)
    obs = np.isfinite(n) & (n > 0)
    cap = float(np.quantile(n[obs], float(cap_q)))
    n_cap = np.minimum(n[obs], cap)
    mu = float(np.mean(n_cap))
    w[obs] = n_cap / mu
    out["weight"] = w.astype(float)
    return out, {"cap": cap, "capped_mean": mu, "observed_rows": int(obs.sum())}


def build_weekly_panel(data_dir: Path, settings: Settings, *, verbose: bool = False) -> Tuple[pd.DataFrame, Dict[str, float]]:
    weekly = du.prepare_weekly_panel(str(data_dir), verbose=verbose)
    n_all = int(weekly["metro"].nunique())
    weekly = du.retain_metros_min_weeks(weekly, min_weeks=int(settings.min_metro_weeks), verbose=verbose)
    weekly, consts = apply_formula2_weights(weekly, settings.weight_cap_q)
    require_model_columns(weekly, require_label=False)
    weight_rule(weekly)
    consts["cbsas_before_retention"] = n_all
    consts["retained_cbsas"] = int(weekly["metro"].nunique())
    exp = settings.expect
    if exp:
        if consts["retained_cbsas"] != int(exp["retained_cbsas"]):
            raise ContractError(f"Retained CBSAs {consts['retained_cbsas']} != {exp['retained_cbsas']}")
        if consts["cap"] != float(exp["weight_cap"]):
            raise ContractError(f"Weight cap {consts['cap']} != {exp['weight_cap']}")
        if abs(consts["capped_mean"] - float(exp["weight_capped_mean"])) > 1e-12:
            raise ContractError(f"Capped mean {consts['capped_mean']!r} != {exp['weight_capped_mean']!r}")
    return weekly, consts


@dataclass
class FoldFrames:
    year: int
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    val_ctx_df: pd.DataFrame
    T0p9: float


def fold_frames(weekly: pd.DataFrame, year: int, settings: Settings) -> FoldFrames:
    policy = du.ThresholdPolicy(q_event=float(settings.q_event), post_start_year=int(settings.post_start_year))
    train_df, val_df, val_ctx_df, T0p9, _ = du.make_fold_frames(weekly, val_year=int(year), policy=policy)
    return FoldFrames(int(year), train_df, val_df, val_ctx_df, float(T0p9))


@dataclass
class MLDesign:
    train_origin: pd.DataFrame
    val_origin: pd.DataFrame
    Xtr: object
    Xva: object
    ytr: np.ndarray
    wtr: np.ndarray
    tau_eff: float
    med: pd.Series
    mu: pd.Series
    sd: pd.Series


def ml_design(ff: FoldFrames, feature_cols: Sequence[str], settings: Settings, *, metro_ohe: bool) -> MLDesign:
    """Build the classical model design from training-fold estimates."""
    from model_scripts.ml_models import _filter_min_obs, _fit_metro_ohe

    feature_cols = list(feature_cols)
    med, mu, sd = fit_impute_standardize(ff.train_df, feature_cols, weight_col="weight")
    train_df_p = apply_impute_standardize(ff.train_df, feature_cols, med, mu, sd)
    val_df_p = apply_impute_standardize(ff.val_df, feature_cols, med, mu, sd)

    train_origin = du.filter_scored_origins(train_df_p)
    val_origin = du.filter_scored_origins(val_df_p)
    min_obs = int(settings.min_obs_weeks)
    if min_obs > 0:
        seq_len = int(du.SEQ_LEN_WEEKS)
        train_origin = _filter_min_obs(train_origin, ctx_df=train_df_p, min_obs_weeks=min_obs, seq_len_weeks=seq_len)
        val_ctx_labeled = du.inject_val_labels(ff.val_ctx_df, ff.val_df)
        val_origin = _filter_min_obs(val_origin, ctx_df=val_ctx_labeled, min_obs_weeks=min_obs, seq_len_weeks=seq_len)

    Xtr_num = train_origin.loc[:, feature_cols].to_numpy(dtype=float)
    Xva_num = val_origin.loc[:, feature_cols].to_numpy(dtype=float)
    ytr = pd.to_numeric(train_origin["flu_label"], errors="raise").to_numpy(dtype=int)
    wtr = pd.to_numeric(train_origin["weight"], errors="raise").to_numpy(dtype=float)
    if metro_ohe:
        Xtr_m, Xva_m = _fit_metro_ohe(train_origin["metro"], val_origin["metro"], min_freq=int(settings.metro_ohe_min_freq))
        Xtr = sparse.hstack([sparse.csr_matrix(Xtr_num), Xtr_m], format="csr")
        Xva = sparse.hstack([sparse.csr_matrix(Xva_num), Xva_m], format="csr")
    else:
        Xtr, Xva = Xtr_num, Xva_num
    tau_eff = float(np.average(ytr, weights=wtr))
    return MLDesign(train_origin, val_origin, Xtr, Xva, ytr, wtr, tau_eff, med, mu, sd)


def scored_origin_keys(ff: FoldFrames, settings: Settings) -> pd.DataFrame:
    """Return the eligible forecast keys, labels and weights."""
    val_origin = du.filter_scored_origins(ff.val_df)
    val_ctx_labeled = du.inject_val_labels(ff.val_ctx_df, ff.val_df)
    val_origin = du.filter_origins_min_obs(val_origin, ctx_df=val_ctx_labeled,
                                           min_observed_weeks=int(settings.min_obs_weeks),
                                           seq_len_weeks=int(du.SEQ_LEN_WEEKS))
    out = val_origin.loc[:, KEYS + ["flu_label", "weight", "n_reports"]].copy()
    out["metro"] = out["metro"].astype(str)
    return out.rename(columns={"flu_label": "y_true"})
