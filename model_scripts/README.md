# Base models and ensembles

Use the CPU analysis environment and run the modules from the repository root. Set `GFV_SPARK_DATA_DIR` to the flat directory of [yearly report exports](../data_processing/README.md) and `GFV_SPARK_OOF_DIR` to an output directory for the base fits and ensembles, or keep the defaults, `data/model_input` and `outputs/base_models`.

```shell
python -m model_scripts.ml_models
python -m model_scripts.tcn
python -m model_scripts.tft
python -m model_scripts.nbeat
python -m model_scripts.ensemble_model
```

The first command fits L2 logistic regression, elastic-net logistic regression, and XGBoost. The next three fit the temporal convolutional network, Transformer–LSTM, and N-BEATS. The ensemble runner reads the six full out-of-fold (OOF) files and writes predictions for E0–E3. The base models retain held-out predictions for 2021 to train the first ensembles, and evaluation uses the 2022–2024 target years.

The classical models include training-fold CBSA indicators, while the sequence models use 52 weeks of predictors and location embeddings. Each module's `CONFIG` dictionary gives its settings. To match the study environment, run the sequence modules with a CPU build of PyTorch.

| Ensemble | Combination of earlier OOF predictions |
|---|---|
| E0 | Equal average of XGBoost, L2 logistic, and TCN probabilities, then logistic recalibration. |
| E1 | Logistic regression on the six base-model logits. |
| E2 | The E1 stack followed by a beta-type logistic calibration fitted on the same earlier observations. |
| E3 | Equal average of the deep, linear, and tree family means, then logistic recalibration. |

For each base fit, the full OOF Parquet file feeds ensemble training and the `*_report.parquet` file holds evaluation years. Each ensemble writes its predictions and a decision cutoff per fold, for example `ensemble_E3_oof.parquet` and `ensemble_E3_threshold_by_fold.csv` (columns `fold` and `thr_B`). Supplementary Tables 14 and 15 use the stored cutoffs for weighted precision, recall, accuracy, F1, and Matthews correlation coefficient. The revision runner computes these measures within year before averaging the three yearly estimates.

These scripts do not write a run manifest. Use a fresh output directory for each run, and keep a copy of the module settings, the Python version (`python --version`), and the installed package versions (`python -m pip freeze`) with the outputs.

To plot pooled discrimination and reliability for E3, XGBoost, TCN, and L2 logistic regression, run `python -m helper_classes.plot_figures` with the same `GFV_SPARK_OOF_DIR`, and the module writes the figures under `plots_best_models_pooled/`. The [revision pipeline](../README.md) evaluates the stored primary predictions and separate reference and sensitivity fits.

## Supplementary Table 19 sensitivity settings

Supplementary Table 19 uses point estimates checked against archived predictions and takes its confidence intervals from the archived results. To generate the model outputs for the event, weighting, and evaluation-year analyses, run `ml_models` and `tcn`. For each analysis, start from the default settings and change one entry in both modules’ `CONFIG` dictionaries.

| Supplementary Table 19 analysis | Setting |
|---|---|
| Higher event quantile | `Q_EVENT = 0.95` |
| Weight cap at percentile 90 | `WEIGHT_CAP_Q = 0.90` |
| Unit weights | `WEIGHT_MODE = "unweighted"` |
| Evaluation including 2021 | `REPORT_YEARS = (2021, 2022, 2023, 2024)` |

The full OOF predictions already include 2021, and changing `REPORT_YEARS` adds that fold to the reported predictions, cutoffs, and metrics.

For each training-seed analysis, start from the defaults and set `CONFIG["SEED"]` in all four base-model modules and `SEED` in `ensemble_model` to 31 or 32. Run the five commands above in order with a separate `GFV_SPARK_OOF_DIR` for each seed, and restore the default settings before starting the revision batch.
