"""Task execution with run identity, resume validation and failure propagation."""
from __future__ import annotations

import fnmatch
import json
import logging
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from . import PIPELINE_VERSION
from .config import Paths, Settings
from .contract import FOLD_OF_YEAR, ContractError, FrozenContract, sha256_file
from .ledger import Task, batch_series, build_ledger
from .state import (BLOCKED, FAILED, SUCCEEDED, TaskStore, apply_threads, atomic_to_csv, atomic_to_parquet,
                    atomic_write_json, code_hashes, environment_record, execution_conditions, stable_hash, utc_now)

LOG = logging.getLogger("revision_pipeline")


class Runner:
    def __init__(self, paths: Paths, settings: Settings, contract: FrozenContract, *, expected: Dict,
                 threads: Optional[int] = None):
        self.paths = paths
        self.settings = settings
        self.contract = contract
        self.expected = expected
        self.threads = threads
        self.run_dir = Path(paths.run_dir)
        self.store = TaskStore(self.run_dir)
        self.tasks = build_ledger(contract)
        self.by_id = {t.id: t for t in self.tasks}
        self._panel: Optional[pd.DataFrame] = None
        self._check_import_origin()
        apply_threads(self.threads)

    def _check_import_origin(self) -> None:
        """Check that imported modules come from the recorded source tree."""
        import helper_classes.dataset_builder as dbm
        import helper_classes.model_contract as mcm
        import revision_pipeline as rpm

        root = Path(self.paths.repo_root).resolve()
        for mod in (dbm, mcm, rpm):
            origin = Path(mod.__file__).resolve()
            if root not in origin.parents:
                raise ContractError(f"{mod.__name__} imported from {origin}, not from {root}; fix PYTHONPATH/cwd")

    def input_hashes(self) -> Dict[str, str]:
        from .sources import primary_source_files

        files = sorted(Path(self.paths.data_dir).glob("*.csv")) + primary_source_files(Path(self.paths.primary_run))
        # Reference tables used by the checks (AP reference, recorded hashes) are inputs too.
        files += [Path(self.paths.weekly_counts), Path(self.paths.primary_fold_mean), Path(self.paths.source_identity_checks),
                  Path(self.paths.specification_root) / "analysis_specification" / "input_provenance_checks.json"]
        out = {}
        for p in files:
            out[str(p)] = sha256_file(p) if p.is_file() else "MISSING"
        return out

    def identity(self) -> Dict[str, Any]:
        """Record inputs, settings, source hashes and runtime conditions."""
        return {"pipeline_version": PIPELINE_VERSION, "profile": self.settings.profile,
                "contract": self.contract.identity(), "code": code_hashes(self.paths.repo_root),
                "inputs": self.input_hashes(), "settings": self.settings.as_dict(),
                "execution": execution_conditions(), "threads_requested": self.threads}

    def bind(self, command: str) -> str:
        ident = self.identity()
        ident_hash = stable_hash(ident)
        mpath = self.run_dir / "run_manifest.json"
        if mpath.is_file():
            man = json.loads(mpath.read_text(encoding="utf-8"))
            if man.get("identity_sha256") != ident_hash:
                changed = [k for k in ident if stable_hash(ident[k]) != stable_hash(man.get("identity", {}).get(k))]
                raise ContractError("Run directory is bound to a different code/input/contract/config identity "
                                    f"(changed: {changed}). Use a new run directory.")
        else:
            man = {"identity_sha256": ident_hash, "identity": ident, "created_utc": utc_now(),
                   "paths": self.paths.as_dict(), "invocations": []}
        man["invocations"].append({"command": command, "start_utc": utc_now(),
                                   "environment": environment_record(self.threads)})
        atomic_write_json(mpath, man)
        self.ident_hash = ident_hash
        return ident_hash

    def close_invocation(self, status: str) -> None:
        mpath = self.run_dir / "run_manifest.json"
        man = json.loads(mpath.read_text(encoding="utf-8"))
        man["invocations"][-1].update({"end_utc": utc_now(), "status": status})
        man["task_status"] = {t.id: (self.store.read(t.id) or {}).get("state", "PENDING") for t in self.tasks}
        atomic_write_json(mpath, man)

    def compute_identity(self) -> str:
        """Identity hash without writing anything (dry-run)."""
        self.ident_hash = stable_hash(self.identity())
        return self.ident_hash

    def task_identity(self, task: Task) -> str:
        """Bind each task to its inputs and dependency outputs."""
        dep_out = {}
        for d in task.deps:
            rec = self.store.read(d) or {}
            dep_out[d] = rec.get("outputs") if rec.get("state") == SUCCEEDED else None
        return stable_hash({"run": self.ident_hash, "task": task.id, "params": task.params, "deps": dep_out})

    def select(self, stages: Sequence[str], only: Optional[Sequence[str]]) -> List[Task]:
        out = [t for t in self.tasks if t.stage in stages]
        if only:
            out = [t for t in out if any(fnmatch.fnmatch(t.id, pat) for pat in only)]
        return out

    def plan_rows(self, stages, only) -> List[Dict[str, Any]]:
        rows = []
        for t in self.select(stages, only):
            reason = self.store.validate_success(t.id, self.task_identity(t))
            rows.append({"task": t.id, "stage": t.stage, "analysis": t.analysis, "deps": list(t.deps),
                         "action": "reuse" if reason is None else "run", "reason": reason or "valid success"})
        return rows

    def run(self, stages: Sequence[str], only: Optional[Sequence[str]] = None, *, keep_going: bool = False) -> bool:
        ok_all = True
        for t in self.select(stages, only):
            tid = self.task_identity(t)
            if self.store.validate_success(t.id, tid) is None:
                LOG.info("reuse %s", t.id)
                continue
            bad = [d for d in t.deps if self.store.validate_success(d, self.task_identity(self.by_id[d])) is not None]
            if bad:
                self.store.mark_blocked(t.id, tid, f"dependencies not valid: {bad}")
                LOG.error("blocked %s (deps %s)", t.id, bad)
                ok_all = False
                if not keep_going:
                    return False
                continue
            started = utc_now()
            self.store.mark_running(t.id, tid)
            LOG.info("start %s", t.id)
            try:
                outputs, extra = getattr(self, "_" + t.kind)(t)
                self.store.mark_succeeded(t.id, tid, started, outputs, extra)
                LOG.info("done %s", t.id)
            except Exception as exc:  # recorded, then propagated through dependencies
                self.store.mark_failed(t.id, tid, started, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")
                LOG.error("FAILED %s: %s", t.id, exc)
                ok_all = False
                if not keep_going:
                    return False
        return ok_all

    def out(self, *parts) -> Path:
        p = self.run_dir.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def panel(self) -> pd.DataFrame:
        if self._panel is None:
            self._panel = pd.read_parquet(self.run_dir / "panel" / "weekly_panel.parquet")
        return self._panel

    def series_pred_path(self, series_id: str, year: int) -> Path:
        safe = series_id.replace("/", "__")
        return self.out("predictions", safe, f"fold{FOLD_OF_YEAR[int(year)]}_{year}.parquet")

    def _write_fit(self, task: Task, res: Dict[str, Any]) -> tuple:
        y = int(task.params["year"])
        sid = task.params["series_id"]
        val = res["val_oof"].copy()
        val.insert(0, "series_id", sid)
        p_val = self.series_pred_path(sid, y)
        atomic_to_parquet(val, p_val)
        safe = sid.replace("/", "__")
        p_tr = self.out("train_insample", safe, f"fold{FOLD_OF_YEAR[y]}_{y}.parquet")
        atomic_to_parquet(res["train_oof"], p_tr)
        rec = dict(res["record"])
        rec.update({"series_id": sid, "thr_B": float(res["thr_B"]), "rows": int(len(val))})
        p_rec = self.store.task_dir(task.id) / "record.json"
        atomic_write_json(p_rec, rec)
        return [p_val, p_tr, p_rec], rec

    def _set_threads(self) -> None:
        """Restore the recorded thread count."""
        apply_threads(self.threads)

    def _check_sources(self, task: Task):
        from .sources import check_sources

        exp = self.settings.expect
        rep = check_sources(run=Path(self.paths.primary_run), weekly_counts=Path(self.paths.weekly_counts),
                            data_dir=Path(self.paths.data_dir), expected=self.expected,
                            contract_weekly_sha=self.contract.data["sources"]["weekly_counts"]["sha256"]
                            if self.settings.profile == "production" else None,
                            expect_rows=exp.get("all_rows_by_fold"), expect_n5_rows=exp.get("n5_rows_by_fold"),
                            expect_n5_pos=exp.get("n5_pos_by_fold"))
        p = self.store.task_dir(task.id) / "sources.json"
        atomic_write_json(p, rep)
        if not rep["passed"]:
            raise ContractError(f"Source checks failed: {rep['problems']}")
        return [p], {"passed": True}

    def _panel_build(self, task: Task):
        from .data import build_weekly_panel

        weekly, consts = build_weekly_panel(Path(self.paths.data_dir), self.settings)
        p = self.out("panel", "weekly_panel.parquet")
        atomic_to_parquet(weekly, p)
        self._panel = None
        meta = self.store.task_dir(task.id) / "panel_meta.json"
        consts.update({"rows": int(len(weekly)), "columns": list(map(str, weekly.columns))})
        atomic_write_json(meta, consts)
        return [p, meta], consts

    def _check_linkage(self, task: Task):
        from .data import fold_frames, scored_origin_keys
        from .sources import load_primary, REF_SERIES

        weekly = self.panel()
        preds, _ = load_primary(Path(self.paths.primary_run))
        ref = preds[REF_SERIES]
        rep: Dict[str, Any] = {"folds": {}, "problems": []}
        for y in self.settings.eval_years:
            ff = fold_frames(weekly, y, self.settings)
            keys = scored_origin_keys(ff, self.settings)
            r = ref[ref["fold"] == FOLD_OF_YEAR[y]][["metro", "week_start", "target_week_start", "y_true", "weight", "T0p9"]]
            m = keys.merge(r, on=["metro", "week_start", "target_week_start"], how="outer",
                           suffixes=("_new", "_ob"), indicator=True)
            both = m["_merge"] == "both"
            info = {"new_rows": int(len(keys)), "primary_rows": int(len(r)),
                    "only_new": int((m["_merge"] == "left_only").sum()),
                    "only_primary": int((m["_merge"] == "right_only").sum()),
                    "label_mismatch": int((m.loc[both, "y_true_new"] != m.loc[both, "y_true_ob"]).sum()),
                    "weight_max_abs_diff": float(np.abs(m.loc[both, "weight_new"] - m.loc[both, "weight_ob"]).max()),
                    "T0p9_new": ff.T0p9, "T0p9_primary": float(r["T0p9"].iloc[0])}
            rep["folds"][str(y)] = info
            if info["only_new"] or info["only_primary"] or info["label_mismatch"] or info["weight_max_abs_diff"] > 1e-12 \
                    or info["T0p9_new"] != info["T0p9_primary"]:
                rep["problems"].append(f"linkage mismatch {y}: {info}")
        rep["passed"] = not rep["problems"]
        p = self.store.task_dir(task.id) / "linkage.json"
        atomic_write_json(p, rep)
        if not rep["passed"]:
            raise ContractError("New data layer does not reproduce the primary results key/label/weight/T0.9 set")
        return [p], {"passed": True}

    def _fit_lag_only(self, task: Task):
        from .adapters import fit_lag_only

        return self._write_fit(task, fit_lag_only(self.panel(), int(task.params["year"]), self.settings))

    def _fit_xgb(self, task: Task):
        from .adapters import fit_xgb

        return self._write_fit(task, fit_xgb(self.panel(), int(task.params["year"]), task.params["view"], self.settings))

    def _fit_tcn(self, task: Task):
        from .adapters import fit_tcn

        self._set_threads()
        return self._write_fit(task, fit_tcn(self.panel(), int(task.params["year"]), task.params["view"], self.settings))

    def _fit_tcn_inner(self, task: Task):
        from .adapters import fit_tcn_inner

        self._set_threads()
        rec = fit_tcn_inner(self.panel(), int(task.params["year"]), self.settings)["record"]
        p = self.store.task_dir(task.id) / "record.json"
        atomic_write_json(p, rec)
        return [p], rec

    def _fit_tcn_refit(self, task: Task):
        from .adapters import fit_tcn

        self._set_threads()
        y = int(task.params["year"])
        inner = json.loads((self.store.task_dir(f"fit/AdditionalFits/TCN/early_stopping/inner/{y}") / "record.json")
                           .read_text(encoding="utf-8"))
        res = fit_tcn(self.panel(), y, "full", self.settings, run_epochs=int(inner["E_star"]))
        res["record"]["E_star"] = int(inner["E_star"])
        return self._write_fit(task, res)

    def _check_primary_ap(self, task: Task):
        """Compare fold-mean AP with the archived primary results."""
        from sklearn.metrics import average_precision_score
        from .sources import load_primary, REPORT_FOLDS

        preds, _ = load_primary(Path(self.paths.primary_run))
        stored = pd.read_csv(self.paths.primary_fold_mean)
        rows, problems = [], []
        for label, d in preds.items():
            vals = [average_precision_score(g["y_true"], g["prob"], sample_weight=g["weight"])
                    for _, g in d.groupby("fold") if int(_) in REPORT_FOLDS]
            fm = float(np.mean(vals))
            st = float(stored.loc[stored["model"] == label, "AUPRC"].iloc[0])
            ok = abs(fm - st) <= 1e-12
            rows.append({"model": label, "recomputed": fm, "stored": st, "abs_diff": abs(fm - st), "match": ok})
            if not ok:
                problems.append(label)
        p = self.store.task_dir(task.id) / "primary_ap_check.csv"
        atomic_to_csv(pd.DataFrame(rows), p)
        if problems:
            raise ContractError(f"primary results fold-mean AP mismatch: {problems}")
        return [p], {"models": len(rows)}

    def _eval_collect(self, task: Task):
        from .sources import baselines, load_primary, reference_frame

        preds, thr_ob = load_primary(Path(self.paths.primary_run))
        ref = reference_frame(preds, Path(self.paths.weekly_counts))
        key = ["metro", "week_start", "target_week_start", "fold"]
        table = ref.copy()
        thresholds: Dict[str, Dict[int, float]] = {}
        align = []

        def attach(sid: str, d: pd.DataFrame, thr: Dict[int, float]):
            d = d.copy()
            d["metro"] = d["metro"].astype(str)
            m = ref[key + ["y_true", "weight", "T0p9"]].merge(d[key + ["y_true", "weight", "T0p9", "prob"]], on=key,
                                                              how="outer", suffixes=("", "_s"), indicator=True,
                                                              validate="one_to_one")
            info = {"series_id": sid, "only_reference": int((m["_merge"] == "left_only").sum()),
                    "only_series": int((m["_merge"] == "right_only").sum())}
            both = m["_merge"] == "both"
            info["label_mismatch"] = int((m.loc[both, "y_true"] != m.loc[both, "y_true_s"]).sum())
            info["T0p9_mismatch"] = int((m.loc[both, "T0p9"] != m.loc[both, "T0p9_s"]).sum())
            rel = np.abs(m.loc[both, "weight"] - m.loc[both, "weight_s"]) / m.loc[both, "weight"]
            info["weight_max_rel_diff"] = float(rel.max())
            align.append(info)
            if info["only_reference"] or info["only_series"] or info["label_mismatch"] or info["T0p9_mismatch"] \
                    or info["weight_max_rel_diff"] > 1e-6:
                raise ContractError(f"Series {sid} is not on the reference key/label/weight set: {info}")
            m = m.set_index(key).reindex(pd.MultiIndex.from_frame(ref[key]))
            table[sid] = m["prob"].to_numpy(dtype=float)
            thresholds[sid] = {int(k): float(v) for k, v in thr.items()}

        for label, d in preds.items():
            attach(f"Primary/{label}", d, thr_ob[label])
        for sid in batch_series():
            safe = sid.replace("/", "__")
            parts = [pd.read_parquet(p) for p in sorted((self.run_dir / "predictions" / safe).glob("*.parquet"))]
            d = pd.concat(parts, ignore_index=True)
            thr = {}
            for p in sorted((self.store.root).glob("*")):
                rp = p / "record.json"
                if rp.is_file():
                    r = json.loads(rp.read_text(encoding="utf-8"))
                    if r.get("series_id") == sid:
                        thr[int(r["fold"])] = float(r["thr_B"])
            attach(sid, d, thr)
        for name, v in baselines(ref, Path(self.paths.primary_run)).items():
            table[f"Reference/{name}"] = v
            thresholds[f"Reference/{name}"] = {}
        if table.filter(regex="^(Primary|AdditionalFits|Reference)/").isna().any().any():
            raise ContractError("Missing predictions after alignment")
        p_tab = self.out("eval", "aligned_predictions.parquet")
        atomic_to_parquet(table, p_tab)
        p_thr = self.out("eval", "thresholds.json")
        atomic_write_json(p_thr, thresholds)
        p_al = self.out("eval", "alignment.csv")
        atomic_to_csv(pd.DataFrame(align), p_al)
        outputs = [p_tab, p_thr, p_al]
        for sid, thr in thresholds.items():
            if thr:
                pth = self.out("eval", "thresholds", sid.replace("/", "__") + "_thr_B.csv")
                atomic_to_csv(pd.DataFrame([{"fold": k, "thr_B": v} for k, v in sorted(thr.items())]), pth)
                outputs.append(pth)
        recs = []
        for y in self.settings.eval_years:
            recs.append(json.loads((self.store.task_dir(f"fit/AdditionalFits/Lag-only/{y}") / "record.json").read_text(encoding="utf-8")))
        p_coef = self.out("eval", "lag_only_coefficients.csv")
        atomic_to_csv(pd.DataFrame(recs)[["fold", "year", "coef", "intercept", "mean", "sd", "median_impute",
                                          "coef_sign", "thr_B", "n_iter"]], p_coef)
        es = []
        for y in self.settings.eval_years:
            r = json.loads((self.store.task_dir(f"fit/AdditionalFits/TCN/early_stopping/inner/{y}") / "record.json").read_text(encoding="utf-8"))
            es.append({"fold": r["fold"], "year": r["year"], "E_star": r["E_star"],
                       "inner_loss_by_epoch": json.dumps(r["inner_loss_by_epoch"]),
                       "inner_val_cbsas": r["inner_val_cbsas"],
                       "inner_val_cbsas_absent_from_inner_train": r["inner_val_cbsas_absent_from_inner_train"],
                       "inner_train_sequences": r["inner_train_sequences"], "inner_val_sequences": r["inner_val_sequences"]})
        p_es = self.out("eval", "tcn_es_epochs.csv")
        atomic_to_csv(pd.DataFrame(es), p_es)
        outputs += [p_coef, p_es]
        return outputs, {"series": int(sum(c.startswith(("Primary/", "AdditionalFits/", "Reference/")) for c in table.columns)),
                         "rows": int(len(table))}

    @staticmethod
    def marginal_series_id(name: str) -> str:
        """Map an interval row label to a prediction series."""
        if name == "Lag-only":
            return "AdditionalFits/Lag-only"
        if name in ("Persistence (y_t)", "Climatology (ISO wk)", "Prevalence (const)"):
            return f"Reference/{name}"
        return f"Primary/{name}"

    def _load_table(self):
        table = pd.read_parquet(self.run_dir / "eval" / "aligned_predictions.parquet")
        thr = json.loads((self.run_dir / "eval" / "thresholds.json").read_text(encoding="utf-8"))
        thr = {k: {int(f): v for f, v in d.items()} for k, d in thr.items()}
        series = [c for c in table.columns if c.startswith(("Primary/", "AdditionalFits/", "Reference/"))]
        folds = [FOLD_OF_YEAR[y] for y in self.settings.eval_years]
        return table, thr, series, folds

    def _eval_metrics(self, task: Task):
        from .evaluate import compute_metrics

        table, thr, series, folds = self._load_table()
        by_fold, fm, pooled, counts = compute_metrics(table, series, thr, folds)
        outs = []
        for name, df in (("metrics_by_fold.csv", by_fold), ("metrics_fold_mean.csv", fm),
                         ("metrics_pooled.csv", pooled), ("cohort_counts.csv", counts)):
            p = self.out("eval", name)
            atomic_to_csv(df, p)
            outs.append(p)
        return outs, {"series": len(series)}

    def _eval_bootstrap(self, task: Task):
        from .evaluate import bootstrap_ap, draw_indices, marginal_ci, paired_deltas

        table, thr, series, folds = self._load_table()
        by_fold = pd.read_csv(self.run_dir / "eval" / "metrics_by_fold.csv")
        fm = pd.read_csv(self.run_dir / "eval" / "metrics_fold_mean.csv")
        B, seed = int(self.settings.bootstrap_B), int(self.settings.bootstrap_seed)
        draws = draw_indices(table, folds, B, seed)
        boot = bootstrap_ap(table, series, draws, folds)
        ci = marginal_ci(boot, by_fold, fm, series, folds, B, seed)
        pdlt = paired_deltas(boot, by_fold, fm, self.contract.comparison_groups, folds, B, seed)
        p1, p2 = self.out("eval", "bootstrap_ci.csv"), self.out("eval", "paired_delta.csv")
        atomic_to_csv(ci, p1)
        atomic_to_csv(pdlt, p2)
        return [p1, p2], {"B": B, "seed": seed, "pairs": int(len(pdlt))}

    def _eval_figures(self, task: Task):
        from .evaluate import POPULATIONS, pr_figure

        table, thr, series, folds = self._load_table()
        outs, checks = [], []
        for pop in POPULATIONS:
            tag = "ALL" if pop == "ALL" else "n_ge5"
            p = self.out("eval", "figures", f"pr_pooled_{tag}.png")
            checks += pr_figure(table, self.settings.figure_lineup, pop, folds, p)
            outs.append(p)
        pc = self.out("eval", "figure_ap_check.csv")
        atomic_to_csv(pd.DataFrame(checks), pc)
        return outs + [pc], {"figures": len(outs)}

    def _eval_verify(self, task: Task):
        ev = self.run_dir / "eval"
        problems = []
        ci = pd.read_csv(ev / "bootstrap_ci.csv")
        pdlt = pd.read_csv(ev / "paired_delta.csv")
        if ci["nan_replicates"].isna().any() or pdlt["nan_replicates"].isna().any():
            problems.append("nan_replicates missing")
        need = {self.marginal_series_id(name) for name in self.contract.n5_marginal_rows}
        have = set(ci.loc[(ci.population == "n>=5") & (ci.estimator == "fold_mean"), "series_id"])
        if not need <= have:
            problems.append(f"n>=5 marginal CI rows missing: {sorted(need - have)}")
        n_pairs = sum(len(g["pairs"]) * len(g["population"]) for g in self.contract.comparison_groups)
        if int((pdlt.estimator == "fold_mean").sum()) != n_pairs:
            problems.append("paired fold-mean rows differ from contract pair count")
        if int((pdlt.estimator == "per_fold").sum()) != 3 * 2:
            problems.append("E3-XGB per-fold paired rows missing")
        coef = pd.read_csv(ev / "lag_only_coefficients.csv")
        if coef["coef_sign"].isna().any() or len(coef) != len(self.settings.eval_years):
            problems.append("lag-only coefficient sign not recorded for every fold")
        fig = pd.read_csv(ev / "figure_ap_check.csv")
        pooled = pd.read_csv(ev / "metrics_pooled.csv")
        mm = fig.merge(pooled[["series_id", "population", "AP"]], on=["series_id", "population"], how="left")
        if mm["AP"].isna().any() or not np.array_equal(mm["legend_AP"].to_numpy(), mm["AP"].to_numpy()):
            problems.append("figure legend AP differs from scorer AP")
        es = pd.read_csv(ev / "tcn_es_epochs.csv")
        if es["E_star"].isna().any():
            problems.append("E* missing")
        rep = {"checked_utc": utc_now(), "problems": problems, "passed": not problems,
               "lag_only_coef_signs": coef["coef_sign"].tolist(), "E_star": es["E_star"].tolist()}
        p = self.out("eval", "verification.json")
        atomic_write_json(p, rep)
        if problems:
            raise ContractError(f"Post-run verification failed: {problems}")
        return [p], rep
