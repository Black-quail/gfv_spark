"""Model settings and input paths."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Optional

from helper_classes.model_contract import FEATURE_COLS
from .contract import EVAL_YEARS, RATE_FEATURES, ContractError

FEATURE_VIEWS: Dict[str, tuple] = {
    "full": tuple(FEATURE_COLS),
    "rates_only": tuple(RATE_FEATURES),
    "no_rates": tuple(c for c in FEATURE_COLS if c not in RATE_FEATURES),
    "lag_only": ("p_tilde",),
}


@dataclass(frozen=True)
class Settings:
    profile: str
    seed: int
    q_event: float
    post_start_year: int
    min_metro_weeks: int
    min_obs_weeks: int
    weight_cap_q: float
    ece_bins: int
    eval_years: tuple
    l2: Dict[str, Any]
    xgb: Dict[str, Any]
    tcn: Dict[str, Any]
    bootstrap_B: int
    bootstrap_seed: int
    metro_ohe_min_freq: int = 1
    figure_lineup: tuple = ("Primary/E3", "Primary/XGB", "Primary/TCN", "AdditionalFits/Lag-only")
    expect: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["eval_years"] = list(self.eval_years)
        d["figure_lineup"] = list(self.figure_lineup)
        return d


def read_config_literals(path: Path) -> Dict[str, Any]:
    """Read literal model settings without importing training dependencies."""
    import ast

    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for node in tree.body:
        target = node.target if isinstance(node, ast.AnnAssign) else (node.targets[0] if isinstance(node, ast.Assign) else None)
        if isinstance(target, ast.Name) and target.id == "CONFIG" and isinstance(node.value, ast.Dict):
            out: Dict[str, Any] = {}
            for k, v in zip(node.value.keys, node.value.values):
                try:
                    out[ast.literal_eval(k)] = ast.literal_eval(v)
                except ValueError:
                    continue
            return out
    raise ContractError(f"No literal CONFIG dict found in {path}")


def production_settings(contract) -> Settings:
    """Check model settings against the analysis specification."""
    scripts = Path(__file__).resolve().parents[1] / "model_scripts"
    mc = read_config_literals(scripts / "ml_models.py")
    tc = read_config_literals(scripts / "tcn.py")
    s = Settings(
        profile="production",
        seed=int(mc["SEED"]),
        q_event=float(mc["Q_EVENT"]),
        post_start_year=int(mc["POST_PANDEMIC_START"]),
        min_metro_weeks=int(mc["MIN_METRO_WEEKS"]),
        min_obs_weeks=int(mc["MIN_OBS_WEEKS"]),
        weight_cap_q=float(mc["WEIGHT_CAP_Q"]),
        ece_bins=int(mc["ECE_BINS"]),
        eval_years=tuple(EVAL_YEARS),
        l2={"C": float(mc["L2_C"]), "max_iter": 2000},
        xgb={k: mc[k] for k in mc if k.startswith("XGB_")},
        tcn={k: tc[k] for k in ("D_MODEL", "N_BLOCKS", "KERNEL", "DROPOUT", "EMB_DIM", "METRO_AFFINE_ALPHA",
                                 "METRO_AFFINE_BETA", "BATCH_SIZE", "EPOCHS", "LR", "WEIGHT_DECAY", "GRAD_CLIP",
                                 "SEED", "MIN_OBS_WEEKS", "MIN_METRO_WEEKS", "Q_EVENT", "POST_PANDEMIC_START",
                                 "WEIGHT_MODE", "WEIGHT_CAP_Q")},
        bootstrap_B=contract.bootstrap_B,
        bootstrap_seed=contract.bootstrap_seed,
        metro_ohe_min_freq=int(mc["METRO_OHE_MIN_FREQ"]),
        expect={
            "weight_cap": contract.weight_cap,
            "weight_capped_mean": contract.weight_capped_mean,
            "retained_cbsas": contract.retained_cbsas,
            "all_rows_by_fold": contract.all_rows_by_fold,
            "n5_rows_by_fold": contract.n5_rows_by_fold,
            "n5_pos_by_fold": contract.n5_pos_by_fold,
        },
    )
    problems = []
    if s.seed != 30 or int(s.tcn["SEED"]) != 30:
        problems.append("seed != 30")
    if s.q_event != 0.9 or float(s.tcn["Q_EVENT"]) != 0.9:
        problems.append("Q_EVENT != 0.9")
    if s.post_start_year != 2022 or int(s.tcn["POST_PANDEMIC_START"]) != 2022:
        problems.append("POST_PANDEMIC_START != 2022")
    if s.min_metro_weeks != 26 or s.min_obs_weeks != 26 or int(s.tcn["MIN_OBS_WEEKS"]) != 26:
        problems.append("history rules != 26")
    if s.weight_cap_q != 0.95 or str(mc["WEIGHT_MODE"]) != "capped" or str(s.tcn["WEIGHT_MODE"]) != "capped":
        problems.append("weight mode/cap_q differs from capped 0.95")
    if s.l2["C"] != 1.0:
        problems.append("L2_C != 1.0")
    if int(s.tcn["EPOCHS"]) != 40:
        problems.append("TCN EPOCHS != 40")
    if s.ece_bins != 10:
        problems.append("ECE bins != 10")
    if problems:
        raise ContractError("Model CONFIG differs from the frozen contract: " + "; ".join(problems))
    return s


def toy_settings(base: Optional[Settings] = None) -> Settings:
    """Small models and bootstrap samples for synthetic tests."""
    tcn = {"D_MODEL": 8, "N_BLOCKS": 2, "KERNEL": 3, "DROPOUT": 0.1, "EMB_DIM": 4, "METRO_AFFINE_ALPHA": 0.2,
           "METRO_AFFINE_BETA": 0.2, "BATCH_SIZE": 64, "EPOCHS": 4, "LR": 1e-3, "WEIGHT_DECAY": 1e-4,
           "GRAD_CLIP": 1.0, "SEED": 30, "MIN_OBS_WEEKS": 26, "MIN_METRO_WEEKS": 26, "Q_EVENT": 0.9,
           "POST_PANDEMIC_START": 2022, "WEIGHT_MODE": "capped", "WEIGHT_CAP_Q": 0.95}
    xgb = {"XGB_N_ESTIMATORS": 20, "XGB_MAX_DEPTH": 3, "XGB_LEARNING_RATE": 0.1, "XGB_SUBSAMPLE": 0.8,
           "XGB_COLSAMPLE_BYTREE": 0.8, "XGB_REG_LAMBDA": 1.0, "XGB_REG_ALPHA": 0.5, "XGB_MIN_CHILD_WEIGHT": 5.0,
           "XGB_GAMMA": 0.0, "XGB_TREE_METHOD": "hist"}
    return Settings(profile="toy", seed=30, q_event=0.9, post_start_year=2022, min_metro_weeks=26,
                    min_obs_weeks=26, weight_cap_q=0.95, ece_bins=10, eval_years=tuple(EVAL_YEARS),
                    l2={"C": 1.0, "max_iter": 2000}, xgb=xgb, tcn=tcn, bootstrap_B=40,
                    bootstrap_seed=20260901, expect={})


@dataclass(frozen=True)
class Paths:
    repo_root: Path
    specification_root: Path
    project_root: Path
    data_dir: Path
    primary_run: Path
    run_dir: Path
    weekly_counts: Path
    primary_fold_mean: Path
    source_identity_checks: Path

    @property
    def receipt(self) -> Path:
        return self.specification_root / "analysis_specification" / "freeze_receipt.json"

    def as_dict(self) -> Dict[str, str]:
        return {k: str(v) for k, v in asdict(self).items()}


def default_paths(run_dir: Path, *, project_root: Optional[Path] = None, data_dir: Optional[Path] = None,
                  primary_run: Optional[Path] = None, specification_root: Optional[Path] = None,
                  weekly_counts: Optional[Path] = None, primary_fold_mean: Optional[Path] = None) -> Paths:
    repo_root = Path(__file__).resolve().parents[1]
    project_root = Path(project_root or os.getenv("SPARK_PROJECT_ROOT") or repo_root)
    specification_root = Path(specification_root or repo_root)
    data_dir = Path(data_dir or os.getenv("GFV_SPARK_DATA_DIR") or project_root / "data" / "model_input")
    primary_run = Path(primary_run or os.getenv("SPARK_PRIMARY_RUN") or project_root / "analysis_inputs" / "primary_predictions")
    audit = project_root / "analysis_inputs"
    return Paths(repo_root=repo_root, specification_root=specification_root, project_root=project_root, data_dir=data_dir,
                 primary_run=primary_run, run_dir=Path(run_dir),
                 weekly_counts=Path(weekly_counts) if weekly_counts is not None else audit / "weekly_panel" / "weekly_counts.parquet",
                 primary_fold_mean=Path(primary_fold_mean) if primary_fold_mean is not None else audit / "results_primary" / "02_fold_mean.csv",
                 source_identity_checks=specification_root / "analysis_specification" / "source_identity_checks.json")


def with_overrides(p: Paths, **kw) -> Paths:
    return replace(p, **kw)
