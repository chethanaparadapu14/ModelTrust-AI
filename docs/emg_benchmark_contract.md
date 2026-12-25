# ModelTrust AI - EMG Benchmark Preparation Contract

## 1. Objective

Verify the existing grouped classification API on a
previously unused signal modality.

EMG feature extraction is benchmark preparation, not
a new general-purpose ModelTrust runtime feature.

## 2. Dataset provenance

UCI dataset 481: EMG Data for Gestures.

DOI: 10.24432/C5ZP5C.

The original archive contains 36 participant folders
and 72 recordings.

Original SHA256:

e82247b6478e5a1c5ad621c1f2cc1bb878547c51f01f4e6226abb2a4819ce4ee

## 3. Raw data accounting

Total observations: 4237908.

Valid target observations: 4237907.

Missing target observations: 1.

All eight signal channels contained valid finite
numeric values during the completed profiling.

## 4. Missing target policy

The known missing target occurs in participant 34,
first recording, zero-based row index 79764.

Exclude that row only from the derived supervised
benchmark.

Do not impute its class label.

Do not modify the original data archive.

## 5. Primary benchmark classes

Use classes 1 through 6:

- Hand at rest.
- Fist.
- Wrist flexion.
- Wrist extension.
- Radial deviation.
- Ulnar deviation.

Each class is represented across all 36 participants.

## 6. Explicit class exclusions

Class 0 contains 2725157 unmarked observations.

Class 7 contains 13696 observations from only two
participants.

Exclude both classes from the primary benchmark.

These exclusions define a restricted six-class task;
they must not be interpreted as performance on the
complete original classification problem.

## 7. Eligible raw observations

After excluding one missing target, class 0 and class 7,
the primary benchmark has 1499054 eligible raw
observations before window preparation.

Account for every eligible observation.

## 8. Participant groups

Use the original participant folder identifier.

Preserve all 36 participants.

The participant identifier is metadata and must never
be included in the model feature matrix.

## 9. Window construction

Use non-overlapping windows of exactly 200 observations.

Restart window construction at every recording boundary,
class transition or timestamp discontinuity.

Never combine observations from different recordings,
participants or class labels inside one window.

## 10. Timestamp policy

A timestamp increment must be greater than zero and
no greater than 10 milliseconds within each window.

Split runs whenever this condition is violated.

The 10-millisecond rule is a predefined benchmark
heuristic informed by raw timestamp profiling.

Do not tune this threshold using model performance.

## 11. Incomplete windows

Do not pad incomplete windows.

Account for leftover observations in each eligible run.

Preserve counts of consumed observations and discarded
incomplete-window observations.

## 12. Feature extraction

Compute five numerical statistics independently
for each of the eight EMG channels:

- Signed mean.
- Population standard deviation.
- Root mean square.
- Mean absolute value.
- Mean absolute successive difference.

The resulting feature vector contains 40 values.

## 13. Mathematical definitions

For a window containing n signal values:

Mean = sum(x) / n.

Population standard deviation uses ddof=0.

RMS = sqrt(mean(x squared)).

Mean absolute value = mean(abs(x)).

Mean absolute successive difference =
mean(abs(x[i+1] - x[i])).

## 14. Preprocessing isolation

Feature extraction uses only observations belonging
to the current window.

Do not estimate dataset-wide scaling, imputation or
feature-selection parameters before splitting.

ModelTrust retains responsibility for train-only
model preprocessing.

## 15. Derived dataset schema

The CSV contains:

- 40 numerical feature columns.
- target: integer gesture label.
- group_id: original participant identifier.

Do not use recording names, timestamps, window index
or participant identity as numerical model features.

## 16. Window provenance

Maintain a separate audit record identifying the source
recording, participant, class and original row range
for every generated window.

Use zero-based half-open row boundaries.

The audit record is not included in model training.

## 17. Preparation verification

Verify:

- Original archive checksum.
- All 72 recordings processed.
- All 36 participants retained.
- Exactly six target classes retained.
- All 40 features finite.
- Correct window length and class purity.
- No overlapping source rows.
- Correct timestamp increments.
- Complete raw observation accounting.
- Deterministic feature preparation.

## 18. Evaluation configuration

Use existing ModelTrust public evaluation defaults:

- Logistic regression and KNN.
- Seeds: 42, 123, 202, 340, 512.
- Test fraction: 0.30.
- Split candidates: 100.
- Fixed-test fraction: 0.50.
- Bootstrap repetitions: 2000.
- Bootstrap confidence: 0.95.

Do not adjust the benchmark after inspecting model
performance without declaring a separate experiment.

## 19. Limitations

Non-overlapping windows are not necessarily independent.

Measurements from the same participant and recording
can remain correlated.

The matched protocol does not isolate every possible
source of composition differences.

The conditional bootstrap does not capture all sources
of evaluation uncertainty.

## 20. Data distribution and privacy

The dataset metadata returned no explicit license
field during inspection.

Confirm licensing before public redistribution.

Keep raw data, derived features and window provenance
in ignored local data directories.

Publish only appropriately reviewed aggregate results
and reproducible preparation code when authorized.
