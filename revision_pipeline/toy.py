"""Exercise the forecast pipeline with synthetic reports."""
from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .contract import load_frozen_contract, sha256_file

YEARS = (2020, 2021, 2022, 2023, 2024)


def synth_step6(out_dir: Path, *, n_metros: int = 40, seed: int = 7) -> Path:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    days = pd.date_range("2020-04-01", "2024-12-31", freq="D")
    lam = np.r_[np.linspace(0.5, 4.0, n_metros - 1), 0.01]  # last metro too sparse for the 26-week rule
    metros = [f"Toy Metro {i:02d}, XX" for i in range(n_metros)]
    doy = days.dayofyear.to_numpy()
    season = 0.5 + 0.5 * np.cos(2 * np.pi * (doy - 15) / 365.25)
    frames = []
    for m, (name, l) in enumerate(zip(metros, lam)):
        n = rng.poisson(l, size=len(days))
        base = 0.04 + 0.10 * season * (1 + 0.3 * np.sin(m))
        idx = np.repeat(np.arange(len(days)), n)
        k = idx.size
        if k == 0:
            continue
        d = pd.DataFrame({
            "createday": days[idx].strftime("%Y-%m-%d"),
            "gender": rng.choice(["MALE", "FEMALE"], size=k),
            "age_cat": rng.choice(["<19", "19-64", ">64"], size=k, p=[0.1, 0.7, 0.2]),
            "is_symptom": (rng.random(k) < base[idx]).astype(int),
            "received_flu_vaccine_fully": (rng.random(k) < 0.4).astype(int),
            "ppt": np.round(np.maximum(0, rng.normal(1.0, 2.0, size=len(days)))[idx], 2),
            "tmax": np.round((20 + 10 * np.sin(2 * np.pi * doy / 365.25) + m)[idx], 2),
            "tmin": np.round((8 + 8 * np.sin(2 * np.pi * doy / 365.25) + m)[idx], 2),
            "Metro (CBSA)": name,
        })
        frames.append(d)
    allr = pd.concat(frames, ignore_index=True)
    yr = pd.to_datetime(allr["createday"]).dt.year
    for y in YEARS:
        allr[yr == y].to_csv(out_dir / f"step_6_{y}.csv", index=False)
    return out_dir


def weekly_counts(data_dir: Path) -> pd.DataFrame:
    """Aggregate synthetic reports by CBSA and week."""
    parts = []
    for p in sorted(Path(data_dir).glob("step_6_*.csv")):
        c = pd.read_csv(p, usecols=["createday", "Metro (CBSA)", "is_symptom"], dtype={"Metro (CBSA)": "string"})
        dates = pd.to_datetime(c["createday"]).dt.normalize()
        c = c.assign(metro=c["Metro (CBSA)"], week_start=dates - pd.to_timedelta(dates.dt.weekday, unit="D"),
                     symptom=pd.to_numeric(c["is_symptom"], errors="coerce").fillna(0).astype(int).clip(0, 1))
        parts.append(c.groupby(["metro", "week_start"]).agg(n_reports=("symptom", "size"),
                                                           sym_count=("symptom", "sum")).reset_index())
    w = pd.concat(parts).groupby(["metro", "week_start"])[["n_reports", "sym_count"]].sum().reset_index()
    w["p_tilde"] = (w["sym_count"] + 0.5) / (w["n_reports"] + 1)
    return w


def toy_primary(data_dir: Path, run: Path, settings) -> Dict[str, str]:
    """Fit small base models and generate synthetic comparison predictions."""
    import functools

    from helper_classes import evaluation as ev
    from model_scripts import ml_models, tcn

    run.mkdir(parents=True, exist_ok=True)
    keep_ml, keep_tcn = dict(ml_models.CONFIG), dict(tcn.CONFIG)
    keep_eval = ev.evaluate_binary_probs_by_fold
    # Use fewer bootstrap draws for synthetic data.
    ev.evaluate_binary_probs_by_fold = functools.partial(keep_eval, n_boot=20)
    try:
        ml_models.CONFIG.update({"DATA_DIR": str(data_dir), "OOF_DIR": str(run), "WRITE_TRAIN_PARQUET": True,
                                 "VERBOSE": False, **settings.xgb})
        ml_models.run_all(write_oof=True, verbose=False)
        tcn.CONFIG.update({"DATA_DIR": str(data_dir), "OOF_DIR": str(run),
                           **{k: v for k, v in settings.tcn.items()}})
        tcn.run_all(write_oof=True, verbose=False)
    finally:
        ev.evaluate_binary_probs_by_fold = keep_eval
        ml_models.CONFIG.clear(); ml_models.CONFIG.update(keep_ml)
        tcn.CONFIG.clear(); tcn.CONFIG.update(keep_tcn)

    def logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def sig(z):
        return 1 / (1 + np.exp(-z))

    tcn_rep = pd.read_parquet(run / "oof_tcn_metroEA_report.parquet")
    thr_tcn = pd.read_csv(run / "threshold_by_fold_tcn_metroEA_report.csv")
    for name, a, b in (("tft", 0.8, -0.1), ("nbeats", 0.9, 0.1)):
        d = tcn_rep.copy()
        d["prob"] = sig(a * logit(d["prob"].to_numpy()) + b)
        d.to_parquet(run / f"oof_{name}_metroEA_report.parquet", index=False)
        thr_tcn.to_csv(run / f"threshold_by_fold_{name}_metroEA_report.csv", index=False)
    key = ["metro", "week_start", "target_week_start", "fold"]
    l2 = pd.read_parquet(run / "ml_logit_l2_metro_oof_report.parquet")
    xgb = pd.read_parquet(run / "xgb_logit_metro_oof_report.parquet")[key + ["prob"]].rename(columns={"prob": "px"})
    tc = tcn_rep[key + ["prob"]].rename(columns={"prob": "pt"})
    base = l2.merge(xgb, on=key).merge(tc, on=key)
    thr_xgb = pd.read_csv(run / "xgb_logit_metro_threshold_by_fold_report.csv")
    for i, wts in enumerate([(1, 1, 1), (1, 2, 1), (2, 2, 1), (1, 1, 2)]):
        d = base.drop(columns=["px", "pt"]).copy()
        d["prob"] = (wts[0] * base["prob"] + wts[1] * base["px"] + wts[2] * base["pt"]) / sum(wts)
        d.to_parquet(run / f"ensemble_E{i}_oof.parquet", index=False)
        thr_xgb.to_csv(run / f"ensemble_E{i}_threshold_by_fold.csv", index=False)
    return {"fabricated": ["TFT", "N-BEATS", "E0", "E1", "E2", "E3"], "script_generated": ["L2 GLM", "EN GLM", "XGB", "TCN"]}


def build_toy_world(out: Path, real_specification_root: Path, settings) -> Dict[str, Path]:
    """Build synthetic inputs and saved predictions for the integration test."""
    from sklearn.metrics import average_precision_score
    from .sources import PRIMARY_FILES, PRIMARY_INSAMPLE, load_primary

    out = Path(out)
    data = synth_step6(out / "toy_data" / "model_input")
    run = out / "toy_primary_run"
    info = toy_primary(data, run, settings)
    proj = out / "toy_project"
    audit = proj / "analysis_inputs"
    (audit / "weekly_panel").mkdir(parents=True, exist_ok=True)
    (audit / "results_primary").mkdir(parents=True, exist_ok=True)
    wc = audit / "weekly_panel" / "weekly_counts.parquet"
    weekly_counts(data).to_parquet(wc, index=False)
    preds, _ = load_primary(run)
    rows = []
    for label, d in preds.items():
        rows.append({"model": label, "AUPRC": float(np.mean([average_precision_score(g.y_true, g.prob, sample_weight=g.weight)
                                                             for _, g in d.groupby("fold")]))})
    pd.DataFrame(rows).to_csv(audit / "results_primary" / "02_fold_mean.csv", index=False)
    wp = proj
    (wp / "analysis_specification").mkdir(parents=True, exist_ok=True)
    for f in ("freeze_receipt.json", "output_contract.json", "analysis_protocol.md"):
        shutil.copy2(Path(real_specification_root) / "analysis_specification" / f, wp / "analysis_specification" / f)
    files = [p for p, _ in PRIMARY_FILES.values()] + [PRIMARY_INSAMPLE]
    rc = {"file_sha256": {f: sha256_file(run / f) for f in files},
          "weight_reconstruction": {"weekly_counts_sha256": sha256_file(wc)}}
    (wp / "analysis_specification" / "source_identity_checks.json").write_text(json.dumps(rc, indent=1), encoding="utf-8")
    prov = {"checks": {"input_files": [{"path": str(p), "sha256": sha256_file(p)} for p in sorted(data.glob("*.csv"))]}}
    (wp / "analysis_specification" / "input_provenance_checks.json").write_text(json.dumps(prov, indent=1), encoding="utf-8")
    (out / "TOY_NOT_STUDY_RESULTS.txt").write_text("Synthetic integration fixture. Not study data or results.\n", encoding="utf-8")
    (out / "toy_sources.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return {"data": data, "run": run, "project": proj, "specification_root": wp}


def toy_runner(out: Path, world: Dict[str, Path], settings, run_name: str = "toy_run", threads: Optional[int] = None):
    from .config import default_paths
    from .runner import Runner
    from .sources import expected_hashes

    paths = default_paths(Path(out) / run_name, project_root=world["project"], data_dir=world["data"],
                          primary_run=world["run"], specification_root=world["specification_root"])
    contract = load_frozen_contract(paths.receipt, paths.specification_root)
    exp = expected_hashes(paths.source_identity_checks, paths.specification_root / "analysis_specification" / "input_provenance_checks.json")
    return Runner(paths, settings, contract, expected=exp, threads=threads)


def run_toy(out: Path, *, execute: bool, threads: Optional[int] = None) -> int:
    from .config import toy_settings

    repo = Path(__file__).resolve().parents[1]
    real_wp = repo
    settings = toy_settings()
    if not execute:
        print(f"DRY-RUN: would build a synthetic fixture under {out} and run all 36 tasks with the TOY profile.")
        return 0
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    world = build_toy_world(Path(out), real_wp, settings)
    r = toy_runner(Path(out), world, settings, threads=threads)
    r.bind("toy")
    ok = r.run(("preflight", "fit", "eval"))
    r.close_invocation("SUCCEEDED" if ok else "FAILED")
    return 0 if ok else 2
