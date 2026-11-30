# Retrospective forecasting analysis specification

This specification uses descriptive analysis names. It preserves the adopted population, fitting scope and comparison pairs; labels do not change the analyses.

- Primary results: saved predictions of six base models and four ensembles; stored keys, labels, evaluation weights and event thresholds were checked. Sequence-model training weights and the historical code version could not be independently verified.
- Current-rate baseline: logistic regression using the forecast-origin week's smoothed symptom-positive rate, without CBSA identity.
- Predictor-group ablation: XGBoost and TCN with all predictors, the two rate predictors only, or the two rates excluded. CBSA inputs and history rules are held fixed; rate exclusion applies across the TCN history.
- Training-duration sensitivity: TCN epoch selection on the preceding target year and refitting on all earlier training years, using the prefix of the fixed 40-epoch learning-rate schedule. Earliest minimum weighted binary cross-entropy selects the epoch. Outer event thresholds and full-period weight constants are retained internally.
- Fit counts: 3 current-rate baseline, 18 predictor-group fits, 6 duration-selection/refit fits, total 27. The full 40-epoch TCN is shared by the ablation and duration comparisons.
- Population: 2022-2024, all forecasts and the retrospective target-week report-count stratum of at least five. Sparse forced events remain in training labels.
- Weights: capped origin-week reports divided by the mean capped count; cap 94, mean 13.736704722669312 across 730 retained CBSAs and the full period. These are not population weights.
- Primary summary: equal-year mean non-interpolated weighted average precision. Pooled metrics are separate summaries. CBSA bootstrap samples independently within each year, B=2000, seed 20260901; paired comparisons share draws. Cross-year CBSA dependence and multiplicity are not modelled.
- Primary predictions remain separate from the additional controlled fits. Ensembles are not rebuilt from the latter. Prediction differences alone do not identify their causes.

The executable JSON gives the exact populations, counts and comparison pairs. Scientific settings and numerical model code are unchanged by descriptive naming.
