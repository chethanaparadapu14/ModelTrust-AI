# ModelTrust AI - Benchmark Reproducibility Contract

## 1. Objective

Allow researchers and developers to independently
reproduce the published aggregate benchmark evidence
using the original public datasets.

## 2. Benchmark scope

The reproduction workflow covers:

- UCI Human Activity Recognition.
- Parkinson's Disease Classification.
- EMG Data for Gestures.

No additional runtime model or dataset support is
introduced.

## 3. Dataset acquisition

Obtain datasets from their official UCI repository pages.

Dataset identifiers:

- UCI HAR: 240.
- Parkinson's: 470.
- EMG Gestures: 481.

Follow dataset attribution and licensing requirements.

Do not distribute original or prepared datasets with
the software.

## 4. Source integrity

Record and verify SHA256 checksums of original input
files against the historical benchmark sources.

Fail clearly when input files differ from the verified
benchmark material.

Never modify source files.

## 5. UCI HAR preparation

Combine the original training and testing observations
in their historical order.

Preserve:

- 10299 observations.
- 561 numerical features.
- 30 participants.
- 6 target classes.

Use participant identifiers as evaluation groups.

## 6. Parkinson's preparation

Use the verified numerical speech-feature CSV.

Detect the documented header format.

Preserve:

- 756 observations.
- 753 numerical features.
- 252 participants.
- 2 target classes.

Use id as the group column and class as the target.

## 7. EMG preparation

Follow the existing EMG benchmark preparation contract.

Preserve:

- 36 participants.
- 72 recordings.
- 7049 non-overlapping windows.
- 40 numerical features.
- 6 target classes.

Use exactly 200 observations per window.

Preserve the documented missing-target exclusion,
class exclusions, timestamp rules and feature formulas.

Do not tune preprocessing after observing results.

## 8. Evaluation objective

Use unseen_groups for all three benchmarks.

Exclude group identifiers, labels and provenance
metadata from model features.

Fit learned preprocessing using training data only.

## 9. Model configuration

Use the existing ModelTrust runtime implementations:

- Logistic regression.
- K-nearest neighbors.

Do not alter historical model hyperparameters.

## 10. Experimental configuration

Use:

- Seeds: 42, 123, 202, 340, 512.
- Test fraction: 0.30.
- Split candidates: 100.
- Matched fixed-test fraction: 0.50.

Preserve the historical ranking tie tolerance.

## 11. Model fitting budget

Each dataset requires:

- 20 regular model fits.
- 20 matched model fits.

Expected total: 120 model fits.

Reuse existing experiment results for sensitivity,
ranking and aggregate reporting.

Do not repeat training merely to export summaries.

## 12. Reference benchmark evidence

Compare against:

- day14_sensitivity_summary.csv
- day15_matched_summary.csv
- day17_ranking_summary.csv
- day23_emg_benchmark_summary.csv

Each file contains eight aggregate records.

Total expected records: 32.

## 13. Numerical comparison

Match records using their associated dataset,
model, metric and protocol identifiers.

Compare categorical values and integer counts exactly.

Use an absolute numerical tolerance of 1e-10
for finite floating-point summary fields.

Report actual differences and fail verification when
the tolerance is exceeded.

Do not silently increase the tolerance after a failure.

## 14. Reproduction environment

Record the interpreter and dependency versions.

Use the verified current dependency constraints for
the first reproducibility verification.

Cross-version and cross-platform equality are not
guaranteed by this contract.

## 15. Data privacy

Public reproduction outputs contain aggregate results,
configuration and source integrity information only.

Do not include raw observations, individual predictions,
participant identifiers or detailed window provenance
in public benchmark outputs.

Allow local temporary preparation data when necessary.

## 16. Output and input protection

Accept explicit local dataset paths.

Do not require original development history or reports.

Reject accidental output overwrites.

Preserve the original source datasets and reference
benchmark files.

## 17. Scientific limitations

Positive evaluation gaps do not establish causal leakage.

Ranking reversals do not establish statistical
superiority.

The EMG benchmark represents a restricted
six-class task.

Successful reproduction does not establish clinical
validity or deployment safety.

## 18. Acceptance criteria

- All three datasets prepared correctly.
- All source integrity checks passed.
- Exactly 120 expected model fits.
- All 32 aggregate benchmark records reproduced.
- Numerical comparison requirements satisfied.
- Clean installed-package execution verified.
- Original datasets and reference evidence unchanged.
- No private experimental records required.

Only mark reproduction complete after execution
and verification.
