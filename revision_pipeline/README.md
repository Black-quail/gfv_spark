# Revision analysis

Run the commands below from the repository root. The study batch uses preserved out-of-fold predictions for the primary estimates and adds new fits for three comparisons. Use the [input layout and installation instructions](../README.md) to prepare the environment.

| Comparison | Fits across 2022–2024 |
|---|---|
| Current-rate reference | Three L2 logistic fits use the forecast-origin week's smoothed symptom-positive rate as the sole predictor. |
| Predictor groups | XGBoost and the temporal convolutional network (TCN) each use the full predictors, the two symptom rates alone, or the other nine predictors. The 18 fits include a separate full-model refit for each comparison. |
| Training duration | For each target year, a TCN uses the preceding year for inner validation. The earliest epoch minimizing weighted validation loss sets the duration for a refit on all earlier years. These six fits share the fixed 40-epoch reference from the predictor-group analysis. |

## Run and inspect a batch

```sh
python -m revision_pipeline plan --json
python -m revision_pipeline run --run-dir runs/revision --project-root . --threads 4 --stage preflight --execute
python -m revision_pipeline run --run-dir runs/revision --project-root . --threads 4 --stage all --execute
python -m revision_pipeline status --run-dir runs/revision
```

`plan` reads the specification and lists the task dependencies. `preflight` checks the saved source identities, reconstructs the weekly panel, checks the links to saved predictions, and reproduces the primary fold-mean AP values. `all` reuses completed checks and runs the fits and evaluation. The default for `run` is a dry run. Use `python -m revision_pipeline run --help` for path overrides and task selection.

The execution record in `run_manifest.json` identifies the code, inputs, settings and environment. After an interrupted run, repeat the command in the same environment and directory. The runner checks the recorded outputs before reuse. Choose a fresh run directory when changing inputs, code, or execution settings.

## Read the results

| Output in the run directory | Interpretation |
|---|---|
| `panel/weekly_panel.parquet` | Weekly history used to construct forecast origins and sequence inputs. |
| `eval/aligned_predictions.parquet` | Forecast-level probabilities, outcomes and weights aligned across the primary fits, additional fits and reference predictions. |
| `eval/metrics_by_fold.csv`, `eval/metrics_fold_mean.csv`, `eval/metrics_pooled.csv` | Performance within each year, the equally weighted mean across years, and performance after pooling forecasts. |
| `eval/bootstrap_ci.csv`, `eval/paired_delta.csv` | Marginal AP intervals and paired differences. Each paired comparison shares CBSA draws within year. |
| `eval/lag_only_coefficients.csv`, `eval/tcn_es_epochs.csv` | Year-specific lag-only coefficients and the TCN validation loss at each training epoch. |
| `eval/verification.json` | Final checks on the evaluation outputs. |

The synthetic example creates its own predictions, reference table and input checksums. To inspect an example run, follow the [synthetic example](../README.md#run-the-synthetic-example). The [supplementary analyses](../supplementary_analysis/README.md) and [figure scripts](../figures/README.md) describe their own inputs.
