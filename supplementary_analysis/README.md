# Supplementary analyses

Run these commands from the repository root using the revision environment. Replace `runs/revision` with the output directory from the revision pipeline. The scripts read local files produced by that pipeline.

| Analysis | Inputs under `runs/revision/` | Result |
|---|---|---|
| Pooled AP (Fig. S1) | `eval/aligned_predictions.parquet` | Eight pooled weighted AP estimates and their 95% intervals for E3, XGBoost, TCN and lag-only logistic regression in the two evaluation populations. |
| Symptom-positive event (Table S17) | `run_manifest.json`, `panel/weekly_panel.parquet`, `eval/aligned_predictions.parquet` | Yearly AP, marginal intervals and paired differences for the alternative event definition. |
| Training predictor correlations (Table S5) | `run_manifest.json`, `panel/weekly_panel.parquet`, `train_insample/AdditionalFits__XGB__full/fold*_*.parquet` | All 55 pairwise correlations per training fold and the subset summarized in the supplement. |
| Validation imputation counts | `panel/weekly_panel.parquet`, `eval/aligned_predictions.parquet` | Annual and overall counts and percentages of evaluated forecast origins requiring at least one median replacement. |

```sh
python -m supplementary_analysis.pooled_ap --predictions runs/revision/eval/aligned_predictions.parquet --output outputs/figures/pooled_ap_ci.csv
python -m supplementary_analysis.symptom_positive --run-dir runs/revision --output-dir outputs/supplementary/symptom_positive
python -m supplementary_analysis.predictor_correlations --run-dir runs/revision --output-dir outputs/supplementary/correlations
python -m supplementary_analysis.imputation_counts --run-dir runs/revision
```

**Pooled AP.** Each bootstrap replicate resamples CBSAs within each evaluation year, then combines the selected forecasts across years. The four models share the draws. The CSV gives the plug-in estimate, percentile endpoints and valid replicate count. The study used 2,000 replicates and seed 20260901.

**Symptom-positive event.** The analysis keeps the original yearly thresholds and eligible origins. A positive event also requires at least one symptom-positive target-week report. The script fits XGBoost and lag-only logistic regression for each of 2022–2024, updates persistence using the origin week and estimates the constant score on each training set. It writes `AP_by_year.csv`, `AP_intervals.csv` and `paired_AP_differences.csv` to a new output directory. The yearly and fold-mean intervals use shared CBSA draws within year. The study used four CPU threads.

**Training predictor correlations.** Each fold uses the eleven imputed and standardized numeric predictors at the scored training origins. The calculations use ordinary unweighted Pearson correlations. The output directory contains `predictor_correlations.csv` and `predictor_correlation_summary.csv`. The summary retains the three precipitation pairs and the largest absolute correlation among the remaining pairs, including ties.

**Validation imputation counts.** The script joins scored origin keys to the weekly panel before imputation and counts rows with any missing numeric predictor. It prints the results to standard output.
