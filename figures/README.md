# Manuscript figures

Run these commands from the repository root. In the examples, `runs/revision/eval` is the evaluation directory from `revision_pipeline`. The scripts write PDFs to `outputs/figures/` and create its parent directory as needed.

## Study workflow and model comparisons

Figure 1 is a vector diagram. It uses the cohort counts, threshold and worked example from the manuscript. Its only figure-specific dependency is ReportLab, including its bundled Vera fonts.

```console
python -m pip install reportlab==4.4.9
python figures/workflow.py outputs/figures/Figure_1.pdf
python figures/paired.py runs/revision/eval/paired_delta.csv outputs/figures/Figure_2.pdf
```

Figure 2 selects nine prespecified contrasts for all eligible forecasts and for weeks with at least five target-week reports. Points show differences in fold-mean weighted average precision (AP). Bars use the paired 95% intervals in the input table. The TCN comparison label uses the 40-epoch schedule. With the synthetic test profile, add `--fixed-epochs 4`.

## Supplementary figures

```console
python -m supplementary_analysis.pooled_ap --predictions runs/revision/eval/aligned_predictions.parquet --output outputs/figures/pooled_ap_ci.csv
python figures/supplementary.py pr runs/revision/eval outputs/figures/Figure_S1.pdf --pooled-ci outputs/figures/pooled_ap_ci.csv
python figures/supplementary.py loss runs/revision/eval outputs/figures/Figure_S2.pdf
python figures/supplementary.py reliability runs/revision/eval outputs/figures/Figure_S3.pdf
```

- **S1** draws weighted precision–recall curves for E3, XGBoost, TCN and the lag-only logistic model. AP is checked against both `metrics_pooled.csv` and the point estimates in `pooled_ap_ci.csv`. Generate the intervals from the same predictions used for the curves.
- **S2** reads `tcn_es_epochs.csv` and draws weighted validation loss by epoch for each evaluation year. Diamonds mark the first minimum and open circles mark the last epoch of the fixed schedule.
- **S3** groups predictions into ten equal-width probability bins. It uses the exposure weights to calculate the mean probability and event frequency in each occupied bin and checks pooled expected calibration error against `metrics_pooled.csv`.

S1 and S3 read local forecast rows from `aligned_predictions.parquet`. The figure files contain curves and summaries. The analysis dependencies in the root requirements file cover Figures 2 and S1–S3.
