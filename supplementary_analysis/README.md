# Supplementary analyses

Run these commands from the repository root in the revision environment. The scripts read local files produced by the revision pipeline, and `runs/revision` stands for its output directory.

| Analysis | Inputs under `runs/revision/` | Result |
|---|---|---|
| Pooled AP (Fig. S1) | `eval/aligned_predictions.parquet` | Eight pooled weighted AP estimates and their 95% intervals for E3, XGBoost, TCN, and the lag-only logistic model in the two evaluation populations. |
| Threshold sample and primary events (Supplementary Tables 2 and 3) | `run_manifest.json`, `panel/weekly_panel.parquet`, `eval/aligned_predictions.parquet` | Target-week report counts in the threshold samples, and unweighted counts and weighted shares of eligible events meeting the threshold regardless of symptoms. |
| Symptom-positive event (Supplementary Table 13) | `run_manifest.json`, `panel/weekly_panel.parquet`, `eval/aligned_predictions.parquet` | Yearly AP, marginal intervals, and paired differences for the alternative event definition. |
| Training predictor correlations (Table S5) | `run_manifest.json`, `panel/weekly_panel.parquet`, `train_insample/AdditionalFits__XGB__full/fold*_*.parquet` | All 55 pairwise correlations per training fold and the subset summarized in the supplement. |
| Validation imputation counts | `panel/weekly_panel.parquet`, `eval/aligned_predictions.parquet` | Annual and overall counts and percentages of evaluated forecast origins requiring at least one median replacement. |

```sh
python -m supplementary_analysis.pooled_ap --predictions runs/revision/eval/aligned_predictions.parquet --output outputs/figures/pooled_ap_ci.csv
python -m supplementary_analysis.event_counts --run-dir runs/revision --output-dir outputs/supplementary/event_counts
python -m supplementary_analysis.symptom_positive --run-dir runs/revision --output-dir outputs/supplementary/symptom_positive
python -m supplementary_analysis.predictor_correlations --run-dir runs/revision --output-dir outputs/supplementary/correlations
python -m supplementary_analysis.imputation_counts --run-dir runs/revision
```

**Pooled AP.** A bootstrap replicate resamples CBSAs within each evaluation year and then combines the selected forecasts across years, with the same draws for all four models. The CSV gives the plug-in estimate, percentile endpoints, and valid replicate count. The study used 2,000 replicates and seed 20260901.

**Symptom-positive event.** The analysis keeps the original yearly thresholds and eligible origins, and an event also requires at least one symptom-positive target-week report. For each of 2022–2024, the script fits XGBoost and the lag-only logistic model, updates persistence using the origin week, and estimates the constant score on the training set. It writes `AP_by_year.csv`, `AP_intervals.csv`, and `paired_AP_differences.csv` to a new output directory, and the yearly and fold-mean intervals in these files use shared CBSA draws within year. The study used four CPU threads.

**Training predictor correlations.** For each fold, the script computes ordinary unweighted Pearson correlations among the eleven imputed and standardized numeric predictors at the scored training origins. The output directory contains `predictor_correlations.csv` and `predictor_correlation_summary.csv`. The summary retains the three precipitation pairs and the largest absolute correlation among the remaining pairs, including ties.

**Threshold and event counts.** `threshold_samples.csv` reports the unweighted training quantile and its denominator before the 26-of-52-week history filter. `evaluation_events.csv` reports eligible primary events by target-week report count. It distinguishes events that would qualify even if all target-week reports were symptom-negative from events that actually had zero symptom-positive reports. The weight share uses the total origin-week weight of the events in that year.

**Validation imputation counts.** The script joins scored origins to the weekly panel before imputation and to the preceding calendar week in the same CBSA. It prints counts of origins with missing predictors, with no reports in the preceding week, and with both conditions.
