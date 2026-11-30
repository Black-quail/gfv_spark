# Analysis specification

These files define the revision comparisons and identify the inputs used in the study run. From the repository root, run `python -m revision_pipeline plan` to verify the specification and print the number of tasks and fits. This command reads the specification before any study data are needed.

| File | What it records |
|---|---|
| [analysis_protocol.md](analysis_protocol.md) | The evaluation years, forecast populations, predictor groups, TCN training-duration comparison, exposure weights and AP estimators. |
| [output_contract.json](output_contract.json) | The expected yearly cohort sizes, model pairs, comparison direction, bootstrap settings and fit counts used by the runner. |
| [freeze_receipt.json](freeze_receipt.json) | SHA-256 hashes of the protocol and output contract. These checks operate on the file bytes, including line endings. |
| [input_provenance_checks.json](input_provenance_checks.json) | Filenames and SHA-256 hashes of the five yearly Step 6 CSV inputs. |
| [source_identity_checks.json](source_identity_checks.json) | Hashes of the preserved weekly counts and primary prediction files used for comparisons. |

The archived predictions and the yearly report files are separate local inputs. The revision runner checks these files and the primary fold-mean AP table before producing new study fits. Newly trained models may produce different predictions from the archived primary fits. The [revision runner guide](../revision_pipeline/README.md) explains how to supply the preserved inputs.

The protocol records the verification available when the comparisons were specified. Later checks confirmed the 95th-percentile cap for all three primary sequence models and matched the reconstructed training weights to the reported formula. The primary fits did not retain the per-example training weights or record the exact code version.
