# Shared modeling code

| Module | Purpose |
|---|---|
| `dataset_builder.py` | Read yearly Step 6 exports, construct the Monday-anchored CBSA-week panel, and define fold labels and sequence histories. |
| `model_contract.py` | Select the predictors, fit covariate transformations on the training fold, and pack held-out predictions. |
| `model_engine.py` | Build sequence loaders, fit the neural models, and score validation sequences. |
| `evaluation.py` | Summarize discrimination, calibration, and classification measures from scored forecasts. |
| `plot_figures.py` | Plot pooled precision–recall and reliability curves from saved base and ensemble predictions. |

The model input contains `createday`, `gender`, `age_cat`, `is_symptom`, `received_flu_vaccine_fully`, `ppt`, `tmax`, `tmin`, and `Metro (CBSA)`. See [preprocessing](../data_processing/README.md) for the input layout and [model fitting](../model_scripts/README.md) for the run order.

`prepare_weekly_panel` accepts a flat CSV directory or a single combined CSV. Its output has one row per Core Based Statistical Area (CBSA) and week, including weeks with zero reports. The forecast origin is `week_start`, and the target `target_week_start` is one week later. The model uses the current and previous smoothed symptom rates, weather, and reporting-composition predictors. The outcome compares the target week's smoothed rate with the threshold for its evaluation year.

Base-model runners use the training fold to estimate medians, means, and standard deviations. Held-out predictions identify the CBSA, origin and target weeks, fold, event label (`y_true`), score (`prob`), and exposure weight (`weight`), which depends on the origin-week report count. Evaluation computes exposure-weighted average precision (AP) within each year, and the fold-mean averages the yearly values equally. The pooled plots combine forecast rows across the three years before scoring.
