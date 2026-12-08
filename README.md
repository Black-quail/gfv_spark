# SPARK forecasting analysis

Code for *Participatory surveillance data for local forecasts of elevated symptom reporting activity one week ahead*. The study used Outbreaks Near Me (ONM) reports from the United States to predict whether an area's smoothed symptom rate would reach or exceed a yearly threshold in the following week. The retrospective evaluation comprised 55,141 forecasts across 526 Core Based Statistical Areas in 2022–2024.

## Run the synthetic example

Run these commands from the repository root. The model scripts require Python 3.12 or later because their f-strings reuse the enclosing quotation marks. Use a CPU build of PyTorch for the study workflow, as the revision batch did with CPython 3.14.0 on Windows. The requirements file gives the numerical package versions and the HTTP client for data ingestion.

```sh
python -m pip install -r requirements-revision.txt
python -m revision_pipeline plan
python -m revision_pipeline toy --out runs/synthetic --threads 1 --execute
python -m revision_pipeline status --run-dir runs/synthetic/toy_run
```

Use a fresh output directory for the example. It generates artificial model-input reports and predictions and exercises weekly panel construction, fitting, and evaluation with smaller models and fewer bootstrap samples. The plan describes the study batch of 36 tasks, including 27 fits. Run the synthetic regression tests with the following command.

```sh
python -m unittest discover -s tests -v
```

## Study inputs and analysis

1. **Prepare the reports.** Global Flu View restricts access to de-identified ONM reports under its data-sharing agreements with contributing programs. Researchers may request API access through the Global Flu View website. The preprocessing scripts clean the reports, assign areas from ZIP codes, join daily precipitation and temperature, and export one model-input CSV per year. The ZIP workbooks came from Row Zero and were checked against the HUD–USPS crosswalk and the USPS City State Product. [Preprocessing instructions](data_processing/README.md) · [Global Flu View](https://www.globalfluview.org/) · [ZIP workbooks](https://rowzero.com/blog/zip-code-to-state-county-metro) · [PRISM](https://prism.oregonstate.edu/)
2. **Fit the base models and ensembles.** The shared dataset builder constructs a weekly panel in which an eligible forecast requires reports in the origin and target weeks and at least 26 observed weeks in the 52 weeks ending at the origin. The six base models train on earlier target years, and the four ensembles are fitted to their held-out predictions from prior years. Area retention and the exposure-weight constants use the full study period. [Model commands](model_scripts/README.md) · [Shared modeling utilities](helper_classes/README.md)
3. **Run the revision comparisons.** The revision runner reads the preserved primary predictions, fits the lag-only logistic model, refits XGBoost and the temporal convolutional network with three predictor sets, and evaluates the choice of training duration. The primary summary gives equal weight to each year's exposure-weighted average precision (AP). Paired intervals use the same 2,000 within-year area bootstrap samples for both models. [Analysis specification](analysis_specification/analysis_protocol.md)
4. **Compare the event definitions in Figure 2.** For the second definition, a target week must meet the original threshold and have at least one symptom-positive report. The supplementary analysis refits XGBoost and the lag-only model and applies the same event rule to the origin week for persistence. Figure 2 uses paired AP differences within each definition. Supplementary Figure 4 shows the separate predictor-group and training-duration comparisons. [Supplementary analyses](supplementary_analysis/README.md) · [Figure commands](figures/README.md)

### Inputs for the revision batch

The full study run requires authorized report-level inputs and saved analysis artifacts. These files remain with their custodians, while the synthetic example creates its own counterparts.

| Path under the project root | Contents |
|---|---|
| `data/model_input/` | Five flat model-input CSVs, `step_6_2020.csv` through `step_6_2024.csv` |
| `analysis_inputs/primary_predictions/` | Saved base-model and ensemble prediction files, training scores, and fold-specific decision cutoffs. The source manifest lists the required prediction fingerprints. [File definitions](revision_pipeline/sources.py) · [Source fingerprints](analysis_specification/source_identity_checks.json) |
| `analysis_inputs/weekly_panel/weekly_counts.parquet` | Preserved weekly counts used to check labels and weights and to construct reference predictions |
| `analysis_inputs/results_primary/02_fold_mean.csv` | Saved primary fold-mean results, with `model` and `AUPRC` columns |

With those inputs in place, use a new run directory.

```sh
python -m revision_pipeline run --project-root . --run-dir runs/revision --threads 4 --stage preflight --execute
python -m revision_pipeline run --project-root . --run-dir runs/revision --threads 4 --stage all --execute
python -m revision_pipeline status --run-dir runs/revision
```

Set `OMP_NUM_THREADS=4` and `MKL_NUM_THREADS=4` before starting Python to match the study batch, and use the same environment for both commands. The options `--data-dir`, `--primary-run`, `--weekly-counts`, and `--primary-fold-mean` point to inputs stored elsewhere, and a call without `--execute` shows the plan for those inputs. Before fitting, the runner checks input identity, row alignment, and the reference AP values. A repeated invocation reuses completed tasks when the inputs, code, settings, and recorded outputs match.

### Outputs and interpretation

The run writes its execution record to `run_manifest.json`. In `eval/`, `metrics_by_fold.csv`, `metrics_fold_mean.csv`, and `metrics_pooled.csv` hold the three performance summaries, and `paired_delta.csv` gives paired AP differences with their intervals. The forecast-level records in `aligned_predictions.parquet` stay in the local run directory.

The primary estimates use the preserved model fits. The stored evaluation weights matched the reported formula, as did the stored XGBoost training weights. For the three primary sequence models, the weight cap was documented, but the runs did not retain per-example training weights or record the exact code version. The manuscript reports the additional XGBoost and TCN fits separately. Supplementary Table 19 uses held-out predictions and confidence intervals from the archived sensitivity runs.

The revision batch ran an earlier version of the runner. This release includes input identity checks, configurable paths to saved study inputs, and the fold-specific cutoffs used to evaluate each ensemble. The source fingerprints and synthetic tests document which checks can be repeated with the saved study inputs and which can be run with artificial reports. [Input checks](analysis_specification/README.md) · [Regression tests](tests/README.md)

## Directory guide

| Folder | Use it to |
|---|---|
| [data_processing](data_processing/README.md) | Set up data access, ZIP workbooks, and prepared weather files, then produce the yearly report exports. |
| [helper_classes](helper_classes/README.md) | Find the panel definitions, training-fold transformations, and loss and scoring functions. |
| [model_scripts](model_scripts/README.md) | Fit the six base models and four ensembles and identify their prediction files. |
| [analysis_specification](analysis_specification/README.md) | Inspect the populations, comparisons, software-readable settings, and stored input checksums. |
| [revision_pipeline](revision_pipeline/README.md) | Run the study batch, resume it, and locate the estimates, intervals, and selected epochs. |
| [supplementary_analysis](supplementary_analysis/README.md) | Compare event definitions, check the threshold samples and sparse reporting weeks, and calculate pooled AP intervals, predictor correlations, and imputation counts. |
| [figures](figures/README.md) | Render main Figures 1 and 2 and Supplementary Figures 1–4. |
| [tests](tests/README.md) | Check the modeling and evaluation code using synthetic data. |

The code is provided under the [MIT license](LICENSE).
