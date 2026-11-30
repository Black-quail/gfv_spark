# SPARK forecasting analysis

Code for *Participatory surveillance data for local forecasts of elevated symptom reporting activity one week ahead*. The study used Outbreaks Near Me (ONM) reports from the United States to predict whether an area's smoothed symptom-positive rate would reach or exceed a yearly threshold in the following week. The retrospective evaluation comprised 55,141 forecasts across 526 Core Based Statistical Areas in 2022–2024.

## Run the synthetic example

Run these commands from the repository root. The model scripts require Python 3.12 or later because their f-strings reuse the enclosing quotation marks. The revision batch used CPython 3.14.0 on Windows with CPU PyTorch. Use a CPU build of PyTorch for the study workflow. The requirements file gives the numerical package versions and the HTTP client for data ingestion.

```sh
python -m pip install -r requirements-revision.txt
python -m revision_pipeline plan
python -m revision_pipeline toy --out runs/synthetic --threads 1 --execute
python -m revision_pipeline status --run-dir runs/synthetic/toy_run
```

Use a fresh output directory for the example. It generates artificial model-input reports and predictions and exercises weekly panel construction, fitting and evaluation with smaller models and fewer bootstrap samples. The plan describes the study batch of 36 tasks, including 27 fits. Run the synthetic regression tests with the following command.

```sh
python -m unittest tests.test_revision_pipeline -v
```

## Study inputs and analysis

1. **Prepare the reports.** The study obtained de-identified ONM reports through the Global Flu View API under a data-sharing agreement. Request access through Global Flu View. The preprocessing scripts clean the reports, assign areas from ZIP codes, join daily precipitation and temperature, and export one model-input CSV per year. The ZIP workbooks came from Row Zero and were checked against the HUD–USPS crosswalk and the USPS City State Product. [Preprocessing instructions](data_processing/README.md) · [Global Flu View](https://www.globalfluview.org/) · [ZIP workbooks](https://rowzero.com/blog/zip-code-to-state-county-metro) · [PRISM](https://prism.oregonstate.edu/)
2. **Fit the base models and ensembles.** The shared dataset builder constructs a weekly panel. An eligible forecast requires reports in the origin and target weeks and at least 26 observed weeks in the 52 weeks ending at the origin. The six base models train on earlier target years. The four ensembles use earlier held-out predictions. Area retention and the exposure-weight constants use the full study period. [Model commands](model_scripts/README.md) · [Shared modeling utilities](helper_classes/README.md)
3. **Run the revision comparisons.** The revision runner reads the preserved primary predictions. It fits the current-rate logistic reference, refits XGBoost and the temporal convolutional network with three predictor sets, and evaluates the choice of training duration. The primary summary gives equal weight to each year's exposure-weighted average precision (AP). Paired intervals use the same 2,000 within-year area bootstrap samples for both models. [Analysis specification](analysis_specification/analysis_protocol.md)

### Inputs for the revision batch

The full study run requires authorized report-level inputs and saved analysis artifacts. These files remain with their respective custodians. The synthetic example creates its own counterparts.

| Path under the project root | Contents |
|---|---|
| `data/model_input/` | Five flat model-input CSVs, `step_6_2020.csv` through `step_6_2024.csv` |
| `analysis_inputs/primary_predictions/` | Saved base-model and ensemble prediction files, training scores and fold-specific decision cutoffs. The source manifest lists the required prediction fingerprints. [File definitions](revision_pipeline/sources.py) · [Source fingerprints](analysis_specification/source_identity_checks.json) |
| `analysis_inputs/weekly_panel/weekly_counts.parquet` | Preserved weekly counts used to check labels and weights and construct reference predictions |
| `analysis_inputs/results_primary/02_fold_mean.csv` | Saved primary fold-mean results, with `model` and `AUPRC` columns |

With those inputs in place, use a new run directory.

```sh
python -m revision_pipeline run --project-root . --run-dir runs/revision --threads 4 --stage preflight --execute
python -m revision_pipeline run --project-root . --run-dir runs/revision --threads 4 --stage all --execute
python -m revision_pipeline status --run-dir runs/revision
```

Set `OMP_NUM_THREADS=4` and `MKL_NUM_THREADS=4` before starting Python to match the study batch. Use the same environment for both commands. Use `--data-dir`, `--primary-run`, `--weekly-counts` and `--primary-fold-mean` to point to inputs elsewhere. Omit `--execute` to inspect the plan with your inputs. The runner checks input identity, row alignment and the reference AP values before fitting. A repeated invocation reuses completed tasks when the inputs, code, settings and recorded outputs match.

### Outputs and interpretation

The run writes its execution record to `run_manifest.json`. In `eval/`, `metrics_by_fold.csv`, `metrics_fold_mean.csv` and `metrics_pooled.csv` contain the three performance summaries. `paired_delta.csv` contains paired AP differences and their intervals. `aligned_predictions.parquet` contains forecast-level records and stays in the local run directory.

The primary estimates in the manuscript use the preserved fits. Their stored evaluation weights matched the reported formula, and reconstructed sequence-model training weights agreed with that formula. The primary sequence models did not save their per-example training weights, and the exact primary-fit code version was not recorded. The manuscript reports the additional XGBoost and TCN fits separately. Table S18 draws on earlier archived sensitivity analyses. Its confidence intervals were taken from the archived outputs.

The revision batch ran an earlier version of the runner. This copy uses descriptive names for tasks and outputs, changes the default input paths, and adds options for the weekly counts and the primary fold-mean results. It also protects the input directories when choosing where to write results. A source comparison found the same executable statements in the modules for data preparation within the runner, model fitting, evaluation and task state. The standalone ensemble script now also saves the fold cutoffs used for classification.

## Directory guide

| Folder | Use it to |
|---|---|
| [data_processing](data_processing/README.md) | Set up data access, ZIP workbooks and prepared weather files, then produce the yearly report exports. |
| [helper_classes](helper_classes/README.md) | Find the panel definitions, training-fold transformations, loss and scoring functions. |
| [model_scripts](model_scripts/README.md) | Fit the six base models and four ensembles and identify their prediction files. |
| [analysis_specification](analysis_specification/README.md) | Inspect the populations, comparisons, software-readable settings and stored input checksums. |
| [revision_pipeline](revision_pipeline/README.md) | Run the study batch, resume it, and locate the estimates, intervals and selected epochs. |
| [supplementary_analysis](supplementary_analysis/README.md) | Compute pooled AP intervals, the symptom-positive event sensitivity analysis, predictor correlations and imputation counts. |
| [figures](figures/README.md) | Render Figures 1–2 and S1–S3 from their specified inputs. |
| [tests](tests/README.md) | Check the modeling and evaluation code using synthetic data. |

The code is provided under the [MIT license](LICENSE).
