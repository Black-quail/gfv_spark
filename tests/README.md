# Synthetic regression tests

Run the test suite from the repository root after installing the [analysis dependencies](../requirements-revision.txt).

```sh
python -m unittest tests.test_revision_pipeline -v
```

The tests build artificial yearly report files, reference predictions and a reduced CPU training schedule. They exercise the command-line runner's underlying stages and check:

- the analysis specification, predictor groups and 27-fit plan
- agreement of the XGBoost and TCN adapters with the base-model implementations under matched test settings
- agreement between the fold-specific cutoffs used to evaluate E0–E3 and the cutoffs saved by the standalone ensemble runner
- separation of inner validation from outer evaluation, epoch selection and the learning-rate schedule used for the refit
- weighted AP with tied scores, paired-difference direction, one-class bootstrap draws and weighted F1
- output reuse, failures in prerequisite tasks and detection of changed inputs or execution settings

To keep a synthetic run for inspection after the tests, choose a fresh directory:

```sh
python -m revision_pipeline toy --out runs/example --threads 1 --execute
python -m revision_pipeline status --run-dir runs/example/toy_run
```

Generated outputs are described in the [revision runner guide](../revision_pipeline/README.md#read-the-results). The synthetic values exercise implementation behavior and have no interpretation as study results.
