"""Read and validate the archived primary predictions."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .contract import ContractError, sha256_file

# primary results series: label -> (prediction file, threshold file)
PRIMARY_FILES: Dict[str, Tuple[str, str]] = {
    "L2 GLM": ("ml_logit_l2_metro_oof_report.parquet", "ml_logit_l2_metro_threshold_by_fold_report.csv"),
    "EN GLM": ("panel_logit_en_metro_oof_report.parquet", "panel_logit_en_metro_threshold_by_fold_report.csv"),
    "XGB": ("xgb_logit_metro_oof_report.parquet", "xgb_logit_metro_threshold_by_fold_report.csv"),
    "TCN": ("oof_tcn_metroEA_report.parquet", "threshold_by_fold_tcn_metroEA_report.csv"),
    "TFT": ("oof_tft_metroEA_report.parquet", "threshold_by_fold_tft_metroEA_report.csv"),
    "N-BEATS": ("oof_nbeats_metroEA_report.parquet", "threshold_by_fold_nbeats_metroEA_report.csv"),
    "E0": ("ensemble_E0_oof.parquet", "ensemble_E0_threshold_by_fold.csv"),
    "E1": ("ensemble_E1_oof.parquet", "ensemble_E1_threshold_by_fold.csv"),
    "E2": ("ensemble_E2_oof.parquet", "ensemble_E2_threshold_by_fold.csv"),
    "E3": ("ensemble_E3_oof.parquet", "ensemble_E3_threshold_by_fold.csv"),
}
PRIMARY_INSAMPLE = "xgb_logit_metro_train_insample.parquet"
REPORT_FOLDS = (1, 2, 3)
REF_SERIES = "L2 GLM"  # key/label/weight reference for every comparison


def primary_source_files(run: Path) -> List[Path]:
    files = [run / p for p, _ in PRIMARY_FILES.values()] + [run / t for _, t in PRIMARY_FILES.values()]
    files.append(run / PRIMARY_INSAMPLE)
    return files


def load_primary(run: Path) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Dict[int, float]]]:
    preds, thr = {}, {}
    for label, (pf, tf) in PRIMARY_FILES.items():
        d = pd.read_parquet(run / pf)
        d = d[d["fold"].isin(REPORT_FOLDS)].copy()
        d["metro"] = d["metro"].astype(str)
        preds[label] = d
        t = pd.read_csv(run / tf)
        thr[label] = {int(r.fold): float(r.thr_B) for r in t.itertuples() if int(r.fold) in REPORT_FOLDS}
    return preds, thr


def expected_hashes(source_identity_checks: Path, provenance_checks: Optional[Path]) -> Dict[str, Dict[str, str]]:
    rc = json.loads(Path(source_identity_checks).read_text(encoding="utf-8-sig"))
    out = {"primary": dict(rc["file_sha256"]), "weekly_counts": rc["weight_reconstruction"]["weekly_counts_sha256"],
           "inputs": {}}
    if provenance_checks is not None and Path(provenance_checks).is_file():
        pc = json.loads(Path(provenance_checks).read_text(encoding="utf-8-sig"))
        for x in pc["checks"]["input_files"]:
            out["inputs"][Path(str(x["path"]).replace("\\", "/")).name] = x["sha256"]
    return out


def check_sources(*, run: Path, weekly_counts: Path, data_dir: Path, expected: Dict, contract_weekly_sha: Optional[str],
                  expect_rows: Optional[List[int]], expect_n5_rows: Optional[List[int]],
                  expect_n5_pos: Optional[List[int]]) -> Dict:
    """Hash identity of every reused source and the frozen population counts."""
    rep: Dict = {"primary_files": {}, "inputs": {}, "problems": []}
    for name, digest in expected["primary"].items():
        p = run / name
        if not p.is_file():
            rep["problems"].append(f"missing primary results file {name}")
            continue
        actual = sha256_file(p)
        rep["primary_files"][name] = {"sha256": actual, "match": actual == digest}
        if actual != digest:
            rep["problems"].append(f"primary results hash mismatch {name}")
    for p in primary_source_files(run):
        if not p.is_file():
            rep["problems"].append(f"missing {p.name}")
    wk = sha256_file(weekly_counts)
    rep["weekly_counts_sha256"] = wk
    for exp in (expected.get("weekly_counts"), contract_weekly_sha):
        if exp and wk != exp:
            rep["problems"].append("weekly_counts hash mismatch")
    csvs = sorted(Path(data_dir).glob("*.csv"))
    if not csvs:
        rep["problems"].append(f"no step-6 CSV under {data_dir}")
    for p in csvs:
        actual = sha256_file(p)
        exp = expected.get("inputs", {}).get(p.name)
        rep["inputs"][p.name] = {"sha256": actual, "expected": exp, "match": (exp is None) or (actual == exp)}
        if exp is not None and actual != exp:
            rep["problems"].append(f"input hash mismatch {p.name}")
    if expected.get("inputs") and set(expected["inputs"]) != {p.name for p in csvs}:
        rep["problems"].append("step-6 file set differs from the recorded set")

    preds, _ = load_primary(run)
    ref = preds[REF_SERIES]
    rows = [int((ref["fold"] == f).sum()) for f in REPORT_FOLDS]
    rep["primary_rows_by_fold"] = rows
    if expect_rows is not None and rows != list(expect_rows):
        rep["problems"].append(f"primary results rows {rows} != {expect_rows}")
    pop = reference_frame(preds, weekly_counts)
    n5 = pop[pop["n_target"] >= 5]
    n5_rows = [int((n5["fold"] == f).sum()) for f in REPORT_FOLDS]
    n5_pos = [int(n5.loc[n5["fold"] == f, "y_true"].sum()) for f in REPORT_FOLDS]
    rep["n5_rows_by_fold"], rep["n5_pos_by_fold"] = n5_rows, n5_pos
    if expect_n5_rows is not None and n5_rows != list(expect_n5_rows):
        rep["problems"].append(f"n>=5 rows {n5_rows} != {expect_n5_rows}")
    if expect_n5_pos is not None and n5_pos != list(expect_n5_pos):
        rep["problems"].append(f"n>=5 positives {n5_pos} != {expect_n5_pos}")
    rep["passed"] = not rep["problems"]
    return rep


def reference_frame(preds: Dict[str, pd.DataFrame], weekly_counts: Path) -> pd.DataFrame:
    """primary results reference rows with the target-week report count attached."""
    ref = preds[REF_SERIES][["metro", "week_start", "target_week_start", "fold", "year_snap", "iso_week",
                             "y_true", "weight", "T0p9", "tau"]].copy()
    wk = pd.read_parquet(weekly_counts)[["metro", "week_start", "n_reports", "p_tilde"]].copy()
    wk["metro"] = wk["metro"].astype(str)
    tgt = wk.rename(columns={"week_start": "target_week_start", "n_reports": "n_target", "p_tilde": "p_target"})
    org = wk.rename(columns={"n_reports": "n_origin", "p_tilde": "p_origin"})
    ref = ref.merge(tgt, on=["metro", "target_week_start"], how="left", validate="one_to_one")
    ref = ref.merge(org, on=["metro", "week_start"], how="left", validate="one_to_one")
    if ref[["n_target", "n_origin", "p_target", "p_origin"]].isna().any().any():
        raise ContractError("Target or origin counts missing for reference rows")
    ref["n_target"] = ref["n_target"].astype(int)
    if not np.array_equal((ref["p_target"] >= ref["T0p9"]).astype(int).to_numpy(), ref["y_true"].to_numpy()):
        raise ContractError("Labels do not match p_target >= T0p9 on the reference rows")
    return ref.sort_values(["fold", "metro", "week_start"], kind="mergesort").reset_index(drop=True)


def baselines(ref: pd.DataFrame, run: Path) -> Dict[str, np.ndarray]:
    """Compute persistence, target-week climatology and training prevalence."""
    pers = (ref["p_origin"] >= ref["T0p9"]).astype(float).to_numpy()
    ins = pd.read_parquet(run / PRIMARY_INSAMPLE)
    ins = ins[ins["fold"].isin(REPORT_FOLDS)].copy()
    ins["wy"] = ins["weight"] * ins["y_true"]
    clim = ins.groupby(["fold", "iso_week"]).agg(wy=("wy", "sum"), w=("weight", "sum")).reset_index()
    clim["clim_rate"] = clim["wy"] / clim["w"]
    fr = ins.groupby("fold").agg(wy=("wy", "sum"), w=("weight", "sum")).reset_index()
    fr["fold_rate"] = fr["wy"] / fr["w"]
    c = ref[["fold", "iso_week"]].merge(clim[["fold", "iso_week", "clim_rate"]], on=["fold", "iso_week"], how="left")
    c = c.merge(fr[["fold", "fold_rate"]], on="fold", how="left")
    climv = c["clim_rate"].fillna(c["fold_rate"]).to_numpy(dtype=float)
    return {"Persistence (y_t)": pers, "Climatology (ISO wk)": climv,
            "Prevalence (const)": ref["tau"].to_numpy(dtype=float)}
