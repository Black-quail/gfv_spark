"""Construct the analysis tasks and their dependencies."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from .contract import EVAL_YEARS, FrozenContract

VIEWS = ("full", "rates_only", "no_rates")


@dataclass(frozen=True)
class Task:
    id: str
    stage: str  # preflight | fit | eval
    kind: str
    params: Dict[str, Any] = field(default_factory=dict)
    deps: tuple = ()
    analysis: str = ""  # predictor_group_ablation | training_duration_sensitivity | lag_only | ""


def series_for_fit(task: Task) -> str:
    return task.params["series_id"]


def build_ledger(contract: FrozenContract) -> List[Task]:
    t: List[Task] = [
        Task("check/sources", "preflight", "check_sources"),
        Task("panel/build", "preflight", "panel_build", deps=("check/sources",)),
        Task("check/linkage", "preflight", "check_linkage", deps=("panel/build",)),
        # Reused primary results fold-mean AP must reproduce the stored table before any fit.
        Task("check/primary_ap", "preflight", "check_primary_ap", deps=("check/sources",)),
    ]
    base = ("check/linkage", "check/primary_ap")
    fits: List[Task] = []
    for y in EVAL_YEARS:
        fits.append(Task(f"fit/AdditionalFits/Lag-only/{y}", "fit", "fit_lag_only",
                         {"year": y, "series_id": "AdditionalFits/Lag-only"}, base, "lag_only"))
    for y in EVAL_YEARS:
        for v in VIEWS:
            fits.append(Task(f"fit/AdditionalFits/XGB/{v}/{y}", "fit", "fit_xgb",
                             {"year": y, "view": v, "series_id": f"AdditionalFits/XGB/{v}"}, base, "predictor_group_ablation"))
    for y in EVAL_YEARS:
        for v in VIEWS:
            fits.append(Task(f"fit/AdditionalFits/TCN/{v}/{y}", "fit", "fit_tcn",
                             {"year": y, "view": v, "series_id": f"AdditionalFits/TCN/{v}"}, base, "predictor_group_ablation"))
    for y in EVAL_YEARS:
        fits.append(Task(f"fit/AdditionalFits/TCN/early_stopping/inner/{y}", "fit", "fit_tcn_inner",
                         {"year": y}, base, "training_duration_sensitivity"))
        fits.append(Task(f"fit/AdditionalFits/TCN/early_stopping/refit/{y}", "fit", "fit_tcn_refit",
                         {"year": y, "view": "full", "series_id": "AdditionalFits/TCN/early_stopping"},
                         base + (f"fit/AdditionalFits/TCN/early_stopping/inner/{y}",), "training_duration_sensitivity"))
    t.extend(fits)
    fit_ids = tuple(x.id for x in fits)
    t.extend([
        Task("eval/collect", "eval", "eval_collect", deps=fit_ids + ("check/primary_ap", "check/linkage")),
        Task("eval/metrics", "eval", "eval_metrics", deps=("eval/collect",)),
        Task("eval/bootstrap", "eval", "eval_bootstrap", deps=("eval/collect", "eval/metrics")),
        Task("eval/figures", "eval", "eval_figures", deps=("eval/collect",)),
        Task("eval/verify", "eval", "eval_verify", deps=("eval/metrics", "eval/bootstrap", "eval/figures")),
    ])
    check_ledger(t, contract)
    return t


def check_ledger(tasks: List[Task], contract: FrozenContract) -> Dict[str, int]:
    fits = [x for x in tasks if x.stage == "fit"]
    by = {"predictor_group_ablation": 0, "training_duration_sensitivity": 0, "lag_only": 0}
    for x in fits:
        by[x.analysis] += 1
    fc = contract.fit_count
    if (by["predictor_group_ablation"], by["training_duration_sensitivity"], by["lag_only"], len(fits)) != (fc["predictor_group_ablation"], fc["training_duration_sensitivity"], fc["lag_only"], fc["total"]):
        raise AssertionError(f"Ledger fit counts {by} total {len(fits)} differ from contract {fc}")
    for x in fits:
        if "check/primary_ap" not in x.deps or "check/linkage" not in x.deps:
            raise AssertionError(f"{x.id} must depend on check/primary_ap and check/linkage")
    shared = [x for x in fits if x.kind == "fit_tcn" and x.params["view"] == "full"]
    if len(shared) != len(EVAL_YEARS):
        raise AssertionError("AdditionalFits/TCN/full must be fitted exactly once per outer fold")
    ids = [x.id for x in tasks]
    if len(ids) != len(set(ids)):
        raise AssertionError("Duplicate task ids")
    known = set(ids)
    for x in tasks:
        for d in x.deps:
            if d not in known:
                raise AssertionError(f"{x.id} depends on unknown {d}")
    return {**by, "total": len(fits)}


def batch_series() -> List[str]:
    return (["AdditionalFits/Lag-only"] + [f"AdditionalFits/XGB/{v}" for v in VIEWS] + [f"AdditionalFits/TCN/{v}" for v in VIEWS]
            + ["AdditionalFits/TCN/early_stopping"])
