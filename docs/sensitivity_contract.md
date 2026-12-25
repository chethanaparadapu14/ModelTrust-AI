# Split-Sensitivity Analysis Contract

## 1. Purpose

Provide generalized descriptive analysis of model
performance sensitivity to evaluation strategy.

Compare stratified random-row evaluation against
group-separated evaluation for unseen-group deployment.

The analysis must not assume that random-row
performance is always higher.

A performance gap is not independent proof of leakage.

## 2. Public interface

Module:

    src/modeltrust/sensitivity.py

Public function:

    analyze_sensitivity(
        experiment: ExperimentResult
    ) -> SensitivityResult

The function consumes a completed experiment.

It does not load datasets, create partitions,
fit models, generate predictions, or repeat evaluation.

## 3. Supported metrics

Primary metric:

- Balanced accuracy.

Secondary metric:

- Accuracy.

Both metrics must be analyzed independently.

Input metric values must be finite real numbers
between zero and one, inclusive.

Boolean metric values are invalid.

No metric rounding is permitted before aggregation.

## 4. Input validation

Require an ExperimentResult instance.

Require a supported unseen_groups objective.

Require nonempty unique supported model names.

Require nonempty unique valid integer random seeds.

Require exactly the following strategies:

- stratified_random_row
- group_separated

Validate the experiment configuration and run counts.

Require exactly one run for every configured
model, seed, and strategy combination.

Reject missing, duplicate, or unexpected runs.

Require run and evaluation metadata to agree.

Require positive sample and group counts.

Require consistent dataset and partition dimensions.

Require zero group overlap for group-separated runs.

Require finite valid metric values.

Require matching partitions across models within
each seed and strategy.

Do not modify the input experiment.

## 5. Seed-wise pairing

Pair runs using:

- Model name.
- Random seed.

Each pair must contain exactly one random-row run
and exactly one group-separated run.

Do not pair runs using their list positions alone.

Preserve configured model and seed order.

The two strategies may have different test sizes,
test observations, and test groups.

Using the same seed does not imply identical
test observations across strategies.

## 6. Performance gap

For metric m and seed i:

    gap_i = random_row_i - group_separated_i

The gap is signed.

Positive means random-row performance is higher.

Negative means group-separated performance is higher.

Zero means the difference is numerically negligible
under the defined sign-classification tolerance.

Internally store gaps on the original metric scale.

Convert to percentage points using:

    gap_pp = gap * 100

Do not take absolute values when calculating
signed mean performance gaps.

## 7. Statistical summaries

For each model and metric calculate:

- Number of paired seeds.
- Mean random-row performance.
- Mean group-separated performance.
- Mean signed gap.
- Population standard deviation of signed gaps.
- Minimum signed gap.
- Maximum signed gap.
- Positive gap count.
- Negative gap count.
- Zero gap count.

Use population standard deviation with ddof=0.

For a single seed, standard deviation is zero.

The standard deviation describes observed variation
across configured seeds.

It is not a confidence interval or standard error.

## 8. Numerical conventions

Use a fixed absolute tolerance of 1e-12 on the
original metric scale for gap sign classification.

Positive:

    gap > 1e-12

Negative:

    gap < -1e-12

Zero:

    abs(gap) <= 1e-12

Do not replace stored gaps with zero.

Preserve full available floating-point precision.

Require all computed statistics to be finite.

Require the mean signed gap to agree numerically
with the difference between strategy means.

Require positive, negative, and zero counts
to sum to the number of paired seeds.

## 9. Seed comparison result

SeedComparison must preserve:

- Model name.
- Random seed.
- Random-row accuracy.
- Group-separated accuracy.
- Signed accuracy gap.
- Random-row balanced accuracy.
- Group-separated balanced accuracy.
- Signed balanced accuracy gap.
- Random-row test sample count.
- Group-separated test sample count.
- Random-row overlapping group count.
- Group-separated overlapping group count.

Use immutable scalar fields.

Provide JSON-compatible serialization.

## 10. Metric sensitivity result

MetricSensitivity must preserve:

- Metric name.
- Number of paired seeds.
- Mean random-row performance.
- Mean group-separated performance.
- Mean signed gap.
- Population gap standard deviation.
- Minimum signed gap.
- Maximum signed gap.
- Positive gap count.
- Negative gap count.
- Zero gap count.

Expose percentage-point conversions for gap statistics.

Keep raw metric-scale statistics available.

## 11. Model and complete results

ModelSensitivity must preserve:

- Model name.
- Ordered tuple of SeedComparison objects.
- Accuracy sensitivity summary.
- Balanced accuracy sensitivity summary.

SensitivityResult must preserve:

- Dataset sample count.
- Dataset feature count.
- Dataset class count.
- Dataset group count.
- Deployment objective.
- Configured model names.
- Configured random seeds.
- Requested test size.
- Group-split candidate configuration.
- Ordered tuple of ModelSensitivity objects.
- Number of seed-wise comparison pairs.
- Sign-classification tolerance.
- Standard deviation convention.

Use frozen dataclasses and immutable nested tuples.

Provide independent JSON-compatible dictionaries
through to_dict methods.

Do not copy full partition indices into the
sensitivity result.

## 12. Errors and integrity

Define SensitivityError as a ValueError subclass.

Reject invalid or inconsistent experiment inputs.

Error messages should identify the affected model,
seed, strategy, or metric where applicable.

Do not silently discard invalid runs.

Do not return partial successful analysis.

Do not modify the input experiment.

Do not silently retrain failed configurations.

Unexpected programming errors should propagate.

## 13. Interpretation and scope

The analysis is descriptive.

A positive gap does not establish causal leakage.

A negative gap is valid and must be preserved.

A small gap does not prove reliable deployment.

A large gap may reflect group dependence,
distribution differences, test composition,
or other factors.

Repeated seeds may share observations and groups.

They must not be treated as independent
statistical samples without justification.

Training warnings and convergence status remain
available in the source experiment.

Sensitivity analysis does not certify model quality.

The following are outside this module:

- Matched fixed-test evaluation.
- Confidence intervals.
- Statistical significance testing.
- Model ranking stability.
- Automated deployment recommendations.
- Universal severity thresholds.
- Hyperparameter tuning.
- HTML reporting.
- Regression and multilabel classification.

## 14. Acceptance criteria

Verify manually calculated known examples.

Verify positive, negative, zero, and mixed gaps.

Verify single-seed and multi-seed experiments.

Verify balanced accuracy and accuracy independently.

Verify population standard deviation.

Verify pairing independent of input run order.

Verify preservation of configured model and seed order.

Reject missing, duplicate, and unexpected runs.

Reject invalid metrics and inconsistent metadata.

Verify split reuse and partition integrity.

Verify no additional model training.

Verify input protection and JSON serialization.

Compare real-world results against the verified
Day 13 experiment reports.

Verify all 20 historical model-seed pairs.

Verify all eight model-metric summaries across
the two datasets.

Require all existing automated tests to pass.
