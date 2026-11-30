"""Integration tests with synthetic reports."""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from revision_pipeline.config import FEATURE_VIEWS, toy_settings
from revision_pipeline.contract import ContractError, load_frozen_contract
from revision_pipeline.ledger import build_ledger
from revision_pipeline.state import SUCCEEDED
from revision_pipeline.toy import build_toy_world, toy_runner

REPO = Path(__file__).resolve().parents[1]
REAL_SPECIFICATION_ROOT = REPO
CTX = {}


def setUpModule():
    tmp = Path(tempfile.mkdtemp(prefix="pipeline_toy_"))
    s = toy_settings()
    world = build_toy_world(tmp, REAL_SPECIFICATION_ROOT, s)
    r = toy_runner(tmp, world, s)
    r.bind("test")
    ok = r.run(("preflight", "fit", "eval"))
    r.close_invocation("SUCCEEDED" if ok else "FAILED")
    CTX.update(tmp=tmp, settings=s, world=world, runner=r, ok=ok)


def tearDownModule():
    shutil.rmtree(CTX["tmp"], ignore_errors=True)


def _pred(r, sid):
    d = r.run_dir / "predictions" / sid.replace("/", "__")
    return pd.concat([pd.read_parquet(p) for p in sorted(d.glob("*.parquet"))], ignore_index=True)


KEY = ["metro", "week_start", "target_week_start", "fold"]


class ContractAndLedger(unittest.TestCase):
    def test_full_toy_run_passed(self):
        self.assertTrue(CTX["ok"])
        v = json.loads((CTX["runner"].run_dir / "eval" / "verification.json").read_text())
        self.assertTrue(v["passed"])

    def test_tampered_contract_rejected(self):
        wp = CTX["tmp"] / "tampered_wp"
        shutil.copytree(CTX["world"]["specification_root"], wp)
        p = wp / "analysis_specification" / "output_contract.json"
        p.write_bytes(p.read_bytes() + b" ")
        with self.assertRaises(ContractError):
            load_frozen_contract(wp / "analysis_specification" / "freeze_receipt.json", wp)

    def test_ledger_27_fits_shared_reference(self):
        t = build_ledger(CTX["runner"].contract)
        fits = [x for x in t if x.stage == "fit"]
        self.assertEqual(len(fits), 27)
        self.assertEqual(sum(x.analysis == "predictor_group_ablation" for x in fits), 18)
        self.assertEqual(sum(x.analysis == "training_duration_sensitivity" for x in fits), 6)
        self.assertEqual(sum(x.analysis == "lag_only" for x in fits), 3)
        full_tcn = [x for x in fits if x.kind == "fit_tcn" and x.params["view"] == "full"]
        self.assertEqual(len(full_tcn), 3)
        for x in fits:
            self.assertIn("check/primary_ap", x.deps)
            self.assertIn("check/linkage", x.deps)
        ap = next(x for x in t if x.id == "check/primary_ap")
        self.assertEqual(ap.stage, "preflight")
        refit = [x for x in fits if x.kind == "fit_tcn_refit"]
        for x in refit:
            self.assertIn(f"fit/AdditionalFits/TCN/early_stopping/inner/{x.params['year']}", x.deps)

    def test_feature_views(self):
        self.assertEqual(len(FEATURE_VIEWS["full"]), 11)
        self.assertEqual(FEATURE_VIEWS["rates_only"], ("p_tilde", "p_tilde_lag_1"))
        self.assertEqual(len(FEATURE_VIEWS["no_rates"]), 9)
        self.assertFalse(set(FEATURE_VIEWS["no_rates"]) & set(FEATURE_VIEWS["rates_only"]))


class Equivalence(unittest.TestCase):
    def test_ensemble_files_save_the_evaluated_thresholds(self):
        from unittest.mock import patch
        from model_scripts import ensemble_model as ensemble
        from revision_pipeline.sources import PRIMARY_FILES

        run = CTX["tmp"] / "ensemble_outputs"
        run.mkdir()
        cfg = ensemble.EnsembleConfig()
        base_files = (cfg.ml_logit_l2_metro_file, cfg.panel_logit_en_metro_file, cfg.xgb_logit_metro_file, cfg.tcn_file)
        for name in base_files:
            shutil.copyfile(CTX["world"]["run"] / name, run / name)
        # The synthetic fixture fits four base models. Supply full OOF inputs for the other two.
        shutil.copyfile(run / cfg.tcn_file, run / cfg.tft_file)
        shutil.copyfile(run / cfg.xgb_logit_metro_file, run / cfg.nbeats_file)
        with patch.object(ensemble.mc, "evaluate_from_oof", return_value={}) as evaluate:
            models = ensemble.run_all(oof_dir=str(run))
        self.assertEqual(set(models), {"E0", "E1", "E2", "E3"})
        for model, call in zip(models, evaluate.call_args_list, strict=True):
            oof_file, threshold_file = PRIMARY_FILES[model]
            np.testing.assert_array_equal(pd.read_parquet(run / oof_file)["prob"], call.args[0]["prob"])
            thresholds = pd.read_csv(run / threshold_file, float_precision="round_trip")
            self.assertEqual(list(thresholds.columns), ["fold", "thr_B"])
            self.assertEqual(thresholds["fold"].tolist(), [1, 2, 3])
            self.assertEqual(thresholds.set_index("fold")["thr_B"].to_dict(), call.kwargs["threshold_by_fold"])

    def test_xgb_adapter_reproduces_ml_models(self):
        """AdditionalFits/XGB/full equals the shipped ml_models.run_all XGB on the same data."""
        r = CTX["runner"]
        new = _pred(r, "AdditionalFits/XGB/full")
        ob = pd.read_parquet(CTX["world"]["run"] / "xgb_logit_metro_oof_report.parquet")
        m = new.merge(ob, on=KEY, suffixes=("_n", "_o"), validate="one_to_one")
        self.assertEqual(len(m), len(ob))
        np.testing.assert_array_equal(m["prob_n"].to_numpy(), m["prob_o"].to_numpy())

    def test_tcn_replica_equals_run_deep_outer_cv(self):
        """fit_tcn_outer (fixed epochs) equals model_engine.run_deep_outer_cv for one fold."""
        from helper_classes import dataset_builder as du
        from helper_classes import model_engine as me
        from revision_pipeline.deep import fit_tcn_outer, model_factory_for, opt_config
        import torch

        r, s = CTX["runner"], CTX["settings"]
        weekly = r.panel()
        res = fit_tcn_outer(weekly, 2023, FEATURE_VIEWS["full"], s)
        me.seed_all(int(s.tcn["SEED"]))
        out = me.run_deep_outer_cv(weekly, val_years=(2023,), policy=du.ThresholdPolicy(0.9, 2022),
                                   feature_cols=list(FEATURE_VIEWS["full"]), min_observed_weeks=26,
                                   batch_size=int(s.tcn["BATCH_SIZE"]), epochs=int(s.tcn["EPOCHS"]),
                                   opt_cfg=opt_config(s), device=torch.device("cpu"),
                                   model_factory=model_factory_for(s), verbose=False)
        np.testing.assert_array_equal(res["p_val"], out["val_oof_all"]["prob"].to_numpy())

    def test_refit_at_full_schedule_equals_fixed(self):
        """Selecting all epochs reproduces the fixed-duration TCN."""
        r = CTX["runner"]
        es = pd.read_csv(r.run_dir / "eval" / "tcn_es_epochs.csv")
        a, b = _pred(r, "AdditionalFits/TCN/early_stopping"), _pred(r, "AdditionalFits/TCN/full")
        for f, e in zip(es["fold"], es["E_star"]):
            if int(e) == int(CTX["settings"].tcn["EPOCHS"]):
                x = a[a.fold == f].sort_values(KEY)["prob"].to_numpy()
                y = b[b.fold == f].sort_values(KEY)["prob"].to_numpy()
                np.testing.assert_array_equal(x, y)

    def test_schedule_not_compressed(self):
        """Stopping at E* keeps the 40-epoch-sized cosine schedule (prefix of the full trace)."""
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from helper_classes import model_engine as me
        from revision_pipeline.deep import model_factory_for, opt_config, train_with_schedule

        s = CTX["settings"]
        X = torch.randn(64, 52, 3)
        ds = TensorDataset(X, torch.zeros(64, dtype=torch.long), (torch.rand(64) > 0.8).float(), torch.ones(64))

        def trace(run):
            me.seed_all(1)
            m = model_factory_for(s)(3, n_metros=2)
            return train_with_schedule(m, DataLoader(ds, batch_size=16, shuffle=True), schedule_epochs=5,
                                       run_epochs=run, opt_cfg=opt_config(s), device=torch.device("cpu"))

        full, part = trace(5), trace(2)
        self.assertEqual(part, full[: len(part)])
        self.assertEqual(len(full), 5 * 4)


class training_duration_sensitivityRules(unittest.TestCase):
    def test_inner_split_and_labels(self):
        from revision_pipeline.data import fold_frames
        from revision_pipeline.deep import deep_weekly, inner_frames

        r, s = CTX["runner"], CTX["settings"]
        w = deep_weekly(r.panel(), s)
        ff = fold_frames(w, 2023, s)
        inn = inner_frames(w, ff)
        self.assertTrue((inn["inner_train"]["year_snap"] <= 2021).all())
        self.assertTrue((inn["inner_val"]["year_snap"] == 2022).all())
        self.assertTrue((inn["inner_ctx"]["year_snap"] < 2023).all())
        lab = inn["inner_val"]["flu_label"].dropna()
        lead = inn["inner_val"].loc[lab.index, "p_tilde_lead1"]
        np.testing.assert_array_equal(lab.to_numpy(), (lead >= ff.T0p9).astype(float).to_numpy())
        np.testing.assert_array_equal(inn["inner_train"]["weight"].to_numpy(),
                                      w.loc[w.set_index(["metro", "week_start"]).index.isin(
                                          inn["inner_train"].set_index(["metro", "week_start"]).index), "weight"].to_numpy())

    def test_es_records(self):
        es = pd.read_csv(CTX["runner"].run_dir / "eval" / "tcn_es_epochs.csv")
        self.assertEqual(len(es), 3)
        for _, row in es.iterrows():
            losses = json.loads(row["inner_loss_by_epoch"])
            self.assertEqual(len(losses), int(CTX["settings"].tcn["EPOCHS"]))
            self.assertEqual(int(row["E_star"]), int(np.argmin(losses)) + 1)
            self.assertIn("inner_val_cbsas_absent_from_inner_train", row.index)


class Evaluation(unittest.TestCase):
    def test_ap_ties_and_direction(self):
        from sklearn.metrics import average_precision_score
        from revision_pipeline.evaluate import bootstrap_ap, compute_metrics, draw_indices, paired_deltas

        rng = np.random.default_rng(0)
        n = 600
        t = pd.DataFrame({"metro": rng.choice([f"m{i}" for i in range(30)], n), "fold": rng.choice([1, 2, 3], n),
                          "y_true": (rng.random(n) < 0.2).astype(int), "weight": rng.random(n) + 0.5,
                          "n_target": rng.integers(1, 10, n)})
        t["A/a"] = np.round(rng.random(n), 1)  # heavy ties
        t["A/b"] = t["A/a"]
        t["A/c"] = t["A/a"] * 0.5 + 0.5 * rng.random(n)
        bf, fm, pooled, counts = compute_metrics(t, ["A/a", "A/b", "A/c"], {}, [1, 2, 3])
        g = t[t.fold == 1]
        self.assertEqual(bf.loc[(bf.series_id == "A/a") & (bf.population == "ALL") & (bf.fold == 1), "AP"].iloc[0],
                         average_precision_score(g.y_true, g["A/a"], sample_weight=g.weight))
        draws = draw_indices(t, [1, 2, 3], 30, 20260901)
        boot = bootstrap_ap(t, ["A/a", "A/b", "A/c"], draws, [1, 2, 3])
        groups = [{"id": "x", "population": ["ALL"], "pairs": [{"a": "A/a", "b": "A/b"}, {"a": "A/c", "b": "A/a"}]}]
        pdlt = paired_deltas(boot, bf, fm, groups, [1, 2, 3], 30, 20260901)
        same = pdlt[(pdlt.model == "A/a") & (pdlt.reference == "A/b")].iloc[0]
        self.assertEqual((same.delta_plugin, same.ci_lo, same.ci_hi), (0.0, 0.0, 0.0))
        d = pdlt[(pdlt.model == "A/c")].iloc[0]
        exp = fm.loc[(fm.series_id == "A/c") & (fm.population == "ALL"), "AP"].iloc[0] - \
            fm.loc[(fm.series_id == "A/a") & (fm.population == "ALL"), "AP"].iloc[0]
        self.assertAlmostEqual(d.delta_plugin, exp, places=15)

    def test_one_class_draws_counted(self):
        from revision_pipeline.evaluate import _ci, _fold_mean_reps, bootstrap_ap, draw_indices

        t = pd.DataFrame({"metro": ["a", "b", "c", "d"] * 3, "fold": [1] * 4 + [2] * 4 + [3] * 4,
                          "y_true": [1, 0, 0, 0] * 3, "weight": 1.0, "n_target": 5, "S/x": np.linspace(0, 1, 12)})
        draws = draw_indices(t, [1, 2, 3], 200, 1)
        boot = bootstrap_ap(t, ["S/x"], draws, [1, 2, 3])
        lo, hi, nan_n = _ci(_fold_mean_reps(boot[("ALL", "S/x")]))
        self.assertGreater(nan_n, 0)
        self.assertLess(nan_n, 200)

    def test_series_identity_and_outputs(self):
        r = CTX["runner"]
        ci = pd.read_csv(r.run_dir / "eval" / "bootstrap_ci.csv")
        self.assertTrue({"Primary", "AdditionalFits", "Reference"} <= set(ci.source_series))
        pdlt = pd.read_csv(r.run_dir / "eval" / "paired_delta.csv")
        ablation = pdlt[pdlt.group == "predictor_group_ablation"]
        self.assertTrue(ablation.model.str.startswith("AdditionalFits/").all() and ablation.reference.str.startswith("AdditionalFits/").all())
        duration = pdlt[pdlt.group == "training_duration_sensitivity"]
        self.assertEqual(set(duration.reference), {"AdditionalFits/TCN/full"})
        self.assertEqual(int((pdlt.estimator == "fold_mean").sum()), 18 * 2)
        fig = pd.read_csv(r.run_dir / "eval" / "figure_ap_check.csv")
        pooled = pd.read_csv(r.run_dir / "eval" / "metrics_pooled.csv")
        m = fig.merge(pooled, on=["series_id", "population"])
        np.testing.assert_array_equal(m["legend_AP"].to_numpy(), m["AP"].to_numpy())


class ResumeAndFailure(unittest.TestCase):
    def test_resume_reuses_and_detects_tampering(self):
        r = CTX["runner"]
        r.compute_identity()
        self.assertTrue(all(x["action"] == "reuse" for x in r.plan_rows(("preflight", "fit", "eval"), None)))
        target = next((r.run_dir / "predictions" / "AdditionalFits__Lag-only").glob("*.parquet"))
        orig = target.read_bytes()
        target.write_bytes(orig + b"x")
        rows = {x["task"]: x for x in r.plan_rows(("fit",), None)}
        self.assertEqual(rows[f"fit/AdditionalFits/Lag-only/{2022 if 'fold1' in target.name else 2023 if 'fold2' in target.name else 2024}"]["action"], "run")
        r.bind("test-resume")
        self.assertTrue(r.run(("preflight", "fit", "eval")))
        self.assertEqual(target.read_bytes(), orig)  # deterministic re-fit restored identical bytes
        self.assertTrue(all(x["action"] == "reuse" for x in r.plan_rows(("preflight", "fit", "eval"), None)))

    def test_partial_running_record_is_not_reused(self):
        r = CTX["runner"]
        r.compute_identity()
        tid = "eval/figures"
        rec = r.store.read(tid)
        r.store.mark_running(tid, rec["identity"])
        rows = {x["task"]: x for x in r.plan_rows(("eval",), None)}
        self.assertEqual(rows[tid]["action"], "run")
        r.store.write(tid, rec)

    def test_identity_change_refused(self):
        from dataclasses import replace
        from revision_pipeline.runner import Runner

        r = CTX["runner"]
        r2 = Runner(r.paths, replace(r.settings, bootstrap_B=r.settings.bootstrap_B + 1), r.contract, expected=r.expected)
        with self.assertRaises(ContractError):
            r2.bind("changed")

    def test_failure_blocks_dependents(self):
        from revision_pipeline import runner as runner_mod
        from revision_pipeline.config import with_overrides

        r = CTX["runner"]
        paths = with_overrides(r.paths, run_dir=CTX["tmp"] / "fail_run")
        r3 = runner_mod.Runner(paths, r.settings, r.contract, expected=r.expected)

        def boom(task):
            raise RuntimeError("injected failure")

        r3._fit_lag_only = boom
        r3.bind("fail-test")
        self.assertTrue(r3.run(("preflight",)))
        self.assertFalse(r3.run(("fit",), ["fit/AdditionalFits/Lag-only/*"], keep_going=True))
        self.assertFalse(r3.run(("eval",), ["eval/collect"]))
        self.assertEqual(r3.store.read("fit/AdditionalFits/Lag-only/2022")["state"], "FAILED")
        self.assertEqual(r3.store.read("eval/collect")["state"], "BLOCKED")


def _copy_world(name):
    """Independent copy of the toy project tree (sources and reference tables)."""
    w = dict(CTX["world"])
    dst = CTX["tmp"] / name
    shutil.copytree(w["project"], dst)
    w["project"] = dst
    w["specification_root"] = dst
    return w


class _Counter:
    """Counts model-fit calls made through revision_pipeline.adapters."""

    NAMES = ("fit_lag_only", "fit_xgb", "fit_tcn", "fit_tcn_inner")

    def __enter__(self):
        from revision_pipeline import adapters

        self.mod, self.calls, self.orig = adapters, [], {}
        for n in self.NAMES:
            self.orig[n] = getattr(adapters, n)

            def wrap(*a, _n=n, **k):
                self.calls.append(_n)
                return self.orig[_n](*a, **k)

            setattr(adapters, n, wrap)
        return self

    def __exit__(self, *exc):
        for n, f in self.orig.items():
            setattr(self.mod, n, f)


class APGate(unittest.TestCase):
    """The primary results AP check is a hard prerequisite: no fit is called without it."""

    def _runner(self, world, run_name):
        return toy_runner(CTX["tmp"], world, CTX["settings"], run_name=run_name)

    def test_missing_ap_check_blocks_all_fits(self):
        r = self._runner(CTX["world"], "gate_missing")
        r.bind("gate-missing")
        self.assertTrue(r.run(("preflight",), ["check/sources", "panel/build", "check/linkage"]))
        with _Counter() as c:
            self.assertFalse(r.run(("fit",), None, keep_going=True))
            self.assertFalse(r.run(("fit",), ["fit/AdditionalFits/XGB/*"], keep_going=True))
            self.assertFalse(r.run(("fit",), ["fit/AdditionalFits/Lag-only/2022"]))
        self.assertEqual(c.calls, [])
        states = {t.id: r.store.read(t.id)["state"] for t in r.tasks if t.stage == "fit"}
        self.assertEqual(set(states.values()), {"BLOCKED"})

    def test_failed_ap_check_blocks_fits_and_resume(self):
        w = _copy_world("world_bad_ap")
        ref = w["project"] / "analysis_inputs" / "results_primary" / "02_fold_mean.csv"
        df = pd.read_csv(ref)
        df.loc[df["model"] == "E3", "AUPRC"] += 1e-6
        df.to_csv(ref, index=False)
        r = self._runner(w, "gate_bad")
        r.bind("gate-bad")
        self.assertFalse(r.run(("preflight",), None, keep_going=True))
        self.assertEqual(r.store.read("check/primary_ap")["state"], "FAILED")
        with _Counter() as c:
            self.assertFalse(r.run(("fit",), None, keep_going=True))
            r2 = self._runner(w, "gate_bad")  # resume path, same conditions
            r2.bind("gate-bad-resume")
            self.assertFalse(r2.run(("preflight", "fit"), ["check/primary_ap", "fit/*"], keep_going=True))
        self.assertEqual(c.calls, [])


class ExecutionIdentity(unittest.TestCase):
    def test_same_conditions_resume(self):
        r = CTX["runner"]
        r2 = toy_runner(CTX["tmp"], CTX["world"], CTX["settings"])
        r2.bind("same-conditions")
        self.assertTrue(all(x["action"] == "reuse" for x in r2.plan_rows(("preflight", "fit", "eval"), None)))

    def test_thread_change_refused(self):
        import torch

        orig = torch.get_num_threads()
        try:
            r2 = toy_runner(CTX["tmp"], CTX["world"], CTX["settings"], threads=max(1, orig - 1) if orig > 1 else 2)
            with self.assertRaises(ContractError):
                r2.bind("threads")
        finally:
            torch.set_num_threads(orig)

    def test_package_or_python_change_refused(self):
        from revision_pipeline import runner as runner_mod

        orig = runner_mod.execution_conditions
        for key, val in (("packages", {"numpy": "0.0"}), ("python", "3.99.0")):
            def fake(_k=key, _v=val):
                d = orig()
                d[_k] = {**d[_k], **_v} if isinstance(_v, dict) else _v
                return d

            runner_mod.execution_conditions = fake
            try:
                with self.assertRaises(ContractError):
                    toy_runner(CTX["tmp"], CTX["world"], CTX["settings"]).bind(key)
            finally:
                runner_mod.execution_conditions = orig

    def test_reference_table_change_refused(self):
        w = _copy_world("world_ref_change")
        r = toy_runner(CTX["tmp"], w, CTX["settings"], run_name="ref_change")
        r.bind("first")
        ref = w["project"] / "analysis_inputs" / "results_primary" / "02_fold_mean.csv"
        ref.write_text(ref.read_text() + "\n")
        with self.assertRaises(ContractError):
            toy_runner(CTX["tmp"], w, CTX["settings"], run_name="ref_change").bind("second")


class F1Rule(unittest.TestCase):
    def test_f1_from_weighted_confusion_matrix(self):
        from sklearn.metrics import f1_score
        from revision_pipeline.evaluate import discrete_metrics

        w = np.array([1.0, 2.0, 0.5, 1.5])
        # every prediction wrong
        self.assertEqual(discrete_metrics(np.array([1, 0, 1, 0]), np.array([0.1, 0.9, 0.2, 0.8]), w, 0.5)["F1"], 0.0)
        # no predicted positive, actual positives exist
        self.assertEqual(discrete_metrics(np.array([1, 0, 1, 0]), np.array([0.1, 0.2, 0.3, 0.4]), w, 0.5)["F1"], 0.0)
        # no actual positive, predicted positives exist
        self.assertEqual(discrete_metrics(np.array([0, 0, 0, 0]), np.array([0.9, 0.2, 0.3, 0.4]), w, 0.5)["F1"], 0.0)
        # No observed or predicted positives.
        self.assertTrue(np.isnan(discrete_metrics(np.array([0, 0, 0, 0]), np.array([0.1, 0.2, 0.3, 0.4]), w, 0.5)["F1"]))
        # Missing cutoff.
        self.assertTrue(np.isnan(discrete_metrics(np.array([1, 0, 1, 0]), np.array([0.9, 0.2, 0.3, 0.4]), w, None)["F1"]))
        # ordinary case equals sklearn weighted F1
        y = np.array([1, 0, 1, 0, 1, 0]); p = np.array([0.9, 0.6, 0.4, 0.1, 0.7, 0.3]); ww = np.array([1, 2, 1, 1, 3, 1.0])
        self.assertAlmostEqual(discrete_metrics(y, p, ww, 0.5)["F1"], f1_score(y, (p >= 0.5).astype(int), sample_weight=ww), places=14)


if __name__ == "__main__":
    unittest.main()
