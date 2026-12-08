"""Synthetic checks for the supplementary counts and cutoff-based metrics."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from helper_classes import dataset_builder as du
from helper_classes.model_contract import FEATURE_COLS
from revision_pipeline.evaluate import compute_metrics, discrete_metrics
from supplementary_analysis.event_counts import summarize
from supplementary_analysis.imputation_counts import imputation_counts


class SupplementaryCounts(unittest.TestCase):
    def test_threshold_sample_and_event_denominators(self):
        weekly, forecasts = [], []
        for year in range(2020, 2025):
            origin = pd.Timestamp.fromisocalendar(year, 5, 1)
            target = origin + pd.Timedelta(weeks=1)
            # The first two years give a tied threshold of 1/6. No CBSA
            # has 26 weeks here; eligibility for scoring is supplied separately.
            observations = [(2, 0), (8, 1), (2, 0)] if year < 2022 else [(1, 0), (5, 1), (2, 1)]
            for i, (n, s) in enumerate(observations):
                metro, weight = f"metro{i}", i + 1
                rate = (s + .5) / (n + 1)
                weekly.extend([
                    (metro, origin, target, year, weight, 1, 0, rate),
                    (metro, target, target + pd.Timedelta(weeks=1), year, weight, n, s, np.nan),
                ])
                if year >= 2022:
                    threshold = 1/6 if year == 2022 else float(np.quantile([.25, .25, .5] * (year - 2022), .9))
                    forecasts.append((metro, target, year, n, int(rate >= threshold), weight, threshold))
        panel = pd.DataFrame(weekly, columns=[
            "metro", "week_start", "target_week_start", "year_snap", "weight", "n_reports", "sym_count", du.RATE_LEAD1_COL,
        ])
        predictions = pd.DataFrame(forecasts, columns=["metro", "target_week_start", "year_snap", "n_target", "y_true", "weight", "T0p9"])
        thresholds, events = summarize(panel, predictions, du.ThresholdPolicy(.9, 2022))
        self.assertEqual(thresholds["cbsa_weeks"].tolist(), [3, 6, 3, 6])
        self.assertEqual(thresholds["first_threshold_year"].tolist(), [2020, 2020, 2022, 2022])
        row = events.iloc[0]
        self.assertEqual(row["all_events"], 3)
        self.assertEqual(row["events_regardless_of_symptoms"], 2)
        self.assertEqual(row["events_without_positive_report"], 1)
        self.assertAlmostEqual(row["regardless_of_symptoms_weight_percent"], 100 * 4/6)
        self.assertEqual(events["all_events"].tolist(), [3, 1, 1])

    def test_previous_week_alignment_and_iso_years(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "panel").mkdir()
            (root / "eval").mkdir()
            panel, scored = [], []
            for year in (2022, 2023, 2024):
                target = pd.Timestamp.fromisocalendar(year, 1, 1)
                origin = target - pd.Timedelta(weeks=1)
                for metro in ("A", "B"):
                    prior = {"metro": metro, "week_start": origin - pd.Timedelta(weeks=1),
                             "target_week_start": origin, "n_reports": int(metro == "B")}
                    current = {"metro": metro, "week_start": origin, "target_week_start": target}
                    scored.append({**current, "year_snap": year})
                    features = dict.fromkeys(FEATURE_COLS, 1.)
                    features["p_tilde_lag_1"] = np.nan if metro == "A" else 1.
                    if metro == "B" and year == 2023:
                        features["ppt_log_sum"] = np.nan
                    panel.extend([{**prior, **dict.fromkeys(FEATURE_COLS, 1.)},
                                  {**current, **features, "n_reports": 1}])
            pd.DataFrame(panel).sample(frac=1, random_state=7).to_parquet(root / "panel/weekly_panel.parquet")
            pd.DataFrame(scored).to_parquet(root / "eval/aligned_predictions.parquet")
            counts = imputation_counts(root).set_index("year")
            self.assertEqual(counts.loc[2023, "imputed_rows"], 2)
            self.assertEqual(counts.loc[2023, "imputed_without_prior_reports"], 1)
            self.assertEqual(counts.loc["Overall", "no_prior_reports"], 3)
            self.assertEqual(counts.loc["Overall", "evaluated_rows"], 6)

    def test_weighted_precision_recall_and_fold_average(self):
        scores = np.array([.7, .5, .45, .1])
        y = np.array([1., 0., 1., 0.])
        weights = np.array([1., 3., 2., 4.])
        m = discrete_metrics(y, scores, weights, .5)
        self.assertEqual(m["Precision"], .25)
        self.assertAlmostEqual(m["Recall"], 1/3)
        self.assertTrue(np.isnan(discrete_metrics(y, scores, weights, None)["Recall"]))
        self.assertTrue(np.isnan(discrete_metrics(y, scores, weights, 1.)["Precision"]))
        self.assertEqual(discrete_metrics(y, scores, weights, 1.)["Recall"], 0.)
        table = pd.DataFrame({"y_true": np.tile(y, 2), "Primary/M": np.tile(scores, 2),
                              "weight": np.r_[weights, [10., 1., 2., 4.]], "fold": [1]*4+[2]*4,
                              "metro": ["A", "B"]*4, "n_target": 5})
        _, mean, pooled, _ = compute_metrics(table, ["Primary/M"], {"Primary/M": {1:.5, 2:.5}}, (1,2))
        self.assertAlmostEqual(mean.iloc[0]["Precision"], (.25+10/11)/2)
        self.assertAlmostEqual(pooled.iloc[0]["Precision"], 11/15)


if __name__ == "__main__":
    unittest.main()
