# Manuscript figures

Run these commands from the repository root after installing the [analysis and figure dependencies](../requirements-revision.txt).

The examples use a completed analysis in `runs/revision`. Use the same run for the primary estimates, the symptom-positive refit, and the pooled intervals. To prepare the two additional inputs:

```console
python -m supplementary_analysis.symptom_positive --run-dir runs/revision --output-dir outputs/supplementary/symptom_positive
python -m supplementary_analysis.pooled_ap --predictions runs/revision/eval/aligned_predictions.parquet --output outputs/figures/pooled_ap_ci.csv
```

The symptom-positive analysis refits the models and writes its aggregate estimates to a new directory. The pooled analysis calculates the eight AP intervals used in Supplementary Figure 1.

## Main figures

```console
python figures/workflow.py outputs/figures/Figure_1.pdf
python figures/paired.py runs/revision/eval/paired_delta.csv outputs/figures/Figure_2.pdf --symptom-pairs outputs/supplementary/symptom_positive/paired_AP_differences.csv
```

- **Figure 1.** The diagram shows the forecast timeline, the expanding-window evaluation and a worked example of the event definition. The script draws it from the study design.
- **Figure 2.** Panels show lag-only logistic regression minus persistence and XGBoost minus lag-only logistic regression. Each contrast is shown under the primary definition and the alternative requiring at least one symptom-positive report. Points and paired 95% intervals use differences in yearly exposure-weighted AP, averaged equally across 2022–2024, for all eligible forecasts and for forecasts with at least five target-week reports. The script reads the two input tables at full precision and draws their values rounded to three decimals, as in the manuscript.

## Supplementary figures

```console
python figures/supplementary.py pr runs/revision/eval outputs/figures/SI_pooled_PR.pdf --pooled-ci outputs/figures/pooled_ap_ci.csv
python figures/supplementary.py reliability runs/revision/eval outputs/figures/SI_reliability.pdf
python figures/supplementary.py loss runs/revision/eval outputs/figures/SI_TCN_inner_loss.pdf
python figures/paired.py runs/revision/eval/paired_delta.csv outputs/figures/SI_paired_sensitivity.pdf --sensitivity
```

- **Supplementary Figure 1.** Exposure-weighted precision–recall curves pool all three evaluation years for E3 ensemble, XGBoost, TCN and lag-only logistic regression. The script checks each AP against both the stored pooled metric and the point estimate from the interval calculation.
- **Supplementary Figure 2.** Reliability diagrams show weighted mean predicted probability and weighted observed event frequency in occupied bins from ten equal-width probability bins. The script checks each pooled expected calibration error against the stored metric.
- **Supplementary Figure 3.** Annual TCN inner-validation losses come from `tcn_es_epochs.csv`. Diamonds mark the first epoch with the lowest loss, and open circles mark the final epoch of the fixed schedule.
- **Supplementary Figure 4.** Panel a compares each full XGBoost or TCN refit with refits using only the two rates or excluding both rates. Panel b compares the selected-duration TCN with a separately refitted fixed-duration TCN. Points and paired intervals use the primary event definition and the same fold-mean AP contrast, populations and precision as Figure 2. For a run with a different fixed schedule, pass its duration in epochs using `--fixed-epochs`.

Supplementary Figures 1 and 2 read locally held forecast rows from `aligned_predictions.parquet` and verify their summary metrics against `metrics_pooled.csv`. The figure commands write only the requested PDFs.
