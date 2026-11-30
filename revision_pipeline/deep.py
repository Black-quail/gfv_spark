"""Fit fixed-duration and epoch-selected temporal convolutional networks."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from helper_classes import dataset_builder as du
from helper_classes import model_engine as me
from helper_classes.model_contract import apply_impute_standardize, fit_impute_standardize
from .config import Settings
from .data import FoldFrames, fold_frames


def model_factory_for(settings: Settings) -> Callable[..., nn.Module]:
    from model_scripts.tcn import TCNBinary

    t = settings.tcn

    def _factory(n_features: int, *, n_metros: Optional[int] = None) -> nn.Module:
        if n_metros is None:
            raise ValueError("n_metros is required.")
        return TCNBinary(n_features=int(n_features), d_model=int(t["D_MODEL"]), n_blocks=int(t["N_BLOCKS"]),
                         kernel=int(t["KERNEL"]), dropout=float(t["DROPOUT"]), n_metros=int(n_metros),
                         emb_dim=int(t["EMB_DIM"]), metro_affine_alpha=float(t["METRO_AFFINE_ALPHA"]),
                         metro_affine_beta=float(t["METRO_AFFINE_BETA"]))

    return _factory


def opt_config(settings: Settings) -> me.OptimConfig:
    t = settings.tcn
    return me.OptimConfig(lr=float(t["LR"]), weight_decay=float(t["WEIGHT_DECAY"]),
                          grad_clip_norm=float(t["GRAD_CLIP"]), warmup_frac=0.10)


def train_with_schedule(model: nn.Module, loader: DataLoader, *, schedule_epochs: int, run_epochs: int,
                        opt_cfg: me.OptimConfig, device: torch.device,
                        on_epoch_end: Optional[Callable[[int], None]] = None) -> List[float]:
    """Train for run_epochs on the full cosine schedule and return stepwise rates."""
    schedule_epochs = int(schedule_epochs)
    run_epochs = int(run_epochs)
    if not (1 <= run_epochs <= schedule_epochs):
        raise ValueError(f"run_epochs must be in [1, {schedule_epochs}]; got {run_epochs}")
    total_steps = int(max(1, schedule_epochs * len(loader)))
    opt = me.build_optimizer(model, opt_cfg)
    sched = me.build_cosine_warmup_scheduler(opt, total_steps=total_steps, cfg=opt_cfg)
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    lrs: List[float] = []
    model.train()
    for epoch in range(run_epochs):
        for batch in loader:
            if len(batch) != 4:
                raise RuntimeError("Loader must provide metro_idx for deep models.")
            xb, mb, yb, wb = batch
            xb = xb.to(device)
            mb = mb.to(device).long().view(-1)
            yb = yb.to(device).float().view(-1)
            wb = wb.to(device).float().view(-1)
            opt.zero_grad(set_to_none=True)
            logits = model(xb, mb).view(-1)
            per = loss_fn(logits, yb)
            loss = me.reduce_weighted_loss(per, wb)
            loss.backward()
            me.clip_gradients(model, opt_cfg)
            lrs.append(float(opt.param_groups[0]["lr"]))
            opt.step()
            sched.step()
        if on_epoch_end is not None:
            on_epoch_end(epoch + 1)
            model.train()
    return lrs


def weighted_bce(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Weighted BCE over a full loader, reduced with model_engine.reduce_weighted_loss."""
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    losses, weights = [], []
    model.eval()
    with torch.no_grad():
        for xb, mb, yb, wb in loader:
            logits = model(xb.to(device), mb.to(device).long().view(-1)).view(-1)
            losses.append(loss_fn(logits, yb.to(device).float().view(-1)))
            weights.append(wb.to(device).float().view(-1))
    return float(me.reduce_weighted_loss(torch.cat(losses), torch.cat(weights)).item())


@dataclass
class DeepData:
    train_loader: DataLoader
    val_loader: DataLoader
    train_eval_loader: DataLoader
    train_meta: me.SeqMeta
    val_meta: me.SeqMeta
    n_metros: int
    T0p9: float
    tau_eff: float


def _loaders(train_df: pd.DataFrame, val_ctx_df: pd.DataFrame, val_df: pd.DataFrame, feature_cols: Sequence[str],
             settings: Settings, T0p9: float) -> DeepData:
    feature_cols = list(feature_cols)
    med, mu, sd = fit_impute_standardize(train_df, feature_cols, weight_col="weight")
    train_df_p = apply_impute_standardize(train_df, feature_cols, med, mu, sd)
    val_ctx_df_p = apply_impute_standardize(val_ctx_df, feature_cols, med, mu, sd)
    val_df_p = apply_impute_standardize(val_df, feature_cols, med, mu, sd)
    metros = sorted(pd.Series(train_df_p["metro"].astype(str).unique()).tolist())
    metro_to_idx = {m: j for j, m in enumerate(metros)}
    bs = int(settings.tcn["BATCH_SIZE"])
    min_obs = int(settings.tcn["MIN_OBS_WEEKS"])
    train_loader, train_meta = me.make_train_seq_loader(train_df_p, feature_cols=feature_cols, min_observed_weeks=min_obs,
                                                        batch_size=bs, shuffle=True, return_meta=True, verbose=False,
                                                        metro_to_idx=metro_to_idx)
    val_loader, val_meta = me.make_val_seq_loader(val_ctx_df_p, val_df_p, feature_cols=feature_cols,
                                                  min_observed_weeks=min_obs, batch_size=bs, shuffle=False,
                                                  return_meta=True, verbose=False, metro_to_idx=metro_to_idx)
    train_eval_loader = DataLoader(train_loader.dataset, batch_size=int(train_loader.batch_size), shuffle=False,
                                   drop_last=False)
    y_meta = np.asarray(train_meta.y_true, dtype=float)
    w_meta = np.asarray(train_meta.weight, dtype=float)
    keep = np.isfinite(w_meta) & (w_meta > 0) & np.isfinite(y_meta) & np.isin(y_meta, [0.0, 1.0])
    tau_eff = float(np.average(y_meta[keep], weights=w_meta[keep]))
    return DeepData(train_loader, val_loader, train_eval_loader, train_meta, val_meta, len(metro_to_idx) + 1,
                    float(T0p9), tau_eff)


def deep_weekly(weekly: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Apply the sequence model exposure weights."""
    return me._apply_weekly_weight_scheme(weekly, mode=str(settings.tcn["WEIGHT_MODE"]),
                                          cap_q=float(settings.tcn["WEIGHT_CAP_Q"]))


def fit_tcn_outer(weekly: pd.DataFrame, year: int, feature_cols: Sequence[str], settings: Settings, *,
                  run_epochs: Optional[int] = None, device: Optional[torch.device] = None) -> Dict[str, object]:
    """Outer-fold TCN fit. run_epochs=None means the fixed EPOCHS rule."""
    device = device or torch.device("cpu")
    schedule_epochs = int(settings.tcn["EPOCHS"])
    run_epochs = schedule_epochs if run_epochs is None else int(run_epochs)
    me.seed_all(int(settings.tcn["SEED"]))
    w = deep_weekly(weekly, settings)
    ff = fold_frames(w, year, settings)
    dd = _loaders(ff.train_df, ff.val_ctx_df, ff.val_df, feature_cols, settings, ff.T0p9)
    model = model_factory_for(settings)(int(len(feature_cols)), n_metros=int(dd.n_metros)).to(device)
    lrs = train_with_schedule(model, dd.train_loader, schedule_epochs=schedule_epochs, run_epochs=run_epochs,
                              opt_cfg=opt_config(settings), device=device)
    p_train = me.predict_probs_from_loader(model, dd.train_eval_loader, device=device)
    p_val = me.predict_probs_from_loader(model, dd.val_loader, device=device)
    return {"frames": ff, "data": dd, "p_train": p_train, "p_val": p_val, "lrs": lrs,
            "schedule_epochs": schedule_epochs, "run_epochs": run_epochs}


def inner_frames(weekly_w: pd.DataFrame, ff: FoldFrames) -> Dict[str, pd.DataFrame]:
    """Hold out year Y−1 for epoch selection with the outer-year event threshold."""
    y = int(ff.year)
    tr = ff.train_df
    ys = pd.to_numeric(tr["year_snap"], errors="raise").to_numpy(dtype=int)
    inner_train = tr.loc[ys <= y - 2].copy()
    inner_val = tr.loc[ys == y - 1].copy()
    if inner_train.empty or inner_val.empty:
        raise ValueError(f"Inner split for {y} is empty")
    ws = pd.to_datetime(inner_val["week_start"], errors="raise")
    ctx_start = ws.min() - pd.Timedelta(weeks=du.SEQ_LEN_WEEKS - 1)
    ctx_end = ws.max()
    allw = pd.to_datetime(weekly_w["week_start"], errors="raise")
    ctx = weekly_w.loc[(allw >= ctx_start) & (allw <= ctx_end)].copy()
    if (pd.to_numeric(ctx["year_snap"], errors="raise") >= y).any():
        raise AssertionError("Inner validation context reaches outer test target year")
    sort = ["metro", "week_start"]
    return {
        "inner_train": inner_train.sort_values(sort, kind="mergesort").reset_index(drop=True),
        "inner_val": inner_val.sort_values(sort, kind="mergesort").reset_index(drop=True),
        "inner_ctx": ctx.sort_values(sort, kind="mergesort").reset_index(drop=True),
    }


def fit_tcn_inner(weekly: pd.DataFrame, year: int, feature_cols: Sequence[str], settings: Settings, *,
                  device: Optional[torch.device] = None) -> Dict[str, object]:
    """Select the earliest minimum of weighted validation loss."""
    device = device or torch.device("cpu")
    schedule_epochs = int(settings.tcn["EPOCHS"])
    me.seed_all(int(settings.tcn["SEED"]))
    w = deep_weekly(weekly, settings)
    ff = fold_frames(w, year, settings)
    inn = inner_frames(w, ff)
    dd = _loaders(inn["inner_train"], inn["inner_ctx"], inn["inner_val"], feature_cols, settings, ff.T0p9)
    if len(dd.val_meta.y_true) == 0:
        raise ValueError(f"No inner-validation sequences for {year}")
    model = model_factory_for(settings)(int(len(feature_cols)), n_metros=int(dd.n_metros)).to(device)
    losses: List[float] = []

    def _cb(epoch: int) -> None:
        losses.append(weighted_bce(model, dd.val_loader, device))

    train_with_schedule(model, dd.train_loader, schedule_epochs=schedule_epochs, run_epochs=schedule_epochs,
                        opt_cfg=opt_config(settings), device=device, on_epoch_end=_cb)
    arr = np.asarray(losses, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite inner validation loss")
    e_star = int(np.argmin(arr)) + 1  # Choose the first tied epoch.
    train_metros = set(map(str, dd.train_meta.metro))
    val_metros = set(map(str, dd.val_meta.metro))
    return {"E_star": e_star, "inner_loss_by_epoch": [float(x) for x in arr], "T0p9": ff.T0p9,
            "inner_train_sequences": int(len(dd.train_meta.y_true)),
            "inner_val_sequences": int(len(dd.val_meta.y_true)),
            "inner_val_cbsas": len(val_metros),
            "inner_val_cbsas_absent_from_inner_train": len(val_metros - train_metros)}
