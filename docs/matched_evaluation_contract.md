# Matched Fixed-Test Evaluation Contract

## 1. Purpose

Measure performance sensitivity to controlled exposure
to observations belonging to fixed-test groups.

Unlike ordinary split-sensitivity analysis, both
experimental conditions use identical test observations.

The result is a controlled descriptive comparison,
not proof of causal leakage.

## 2. Supported scope

- ValidatedDataset input.
- Numerical binary and multiclass classification.
- Deployment objective: unseen_groups.
- Logistic regression and KNN.
- Configurable models and random seeds.
- Local execution without network dependencies.

Temporal and site-specific evaluation are outside
the current scope.

## 3. Proposed public interface

run_matched_experiment(
    dataset,
    *,
    models=("logistic_regression", "knn"),
    seeds=(42, 123, 202, 340, 512),
    test_size=0.30,
    fixed_test_fraction=0.50,
    n_candidates=100,
)

test_size specifies the requested initial
group-separated holdout fraction.

fixed_test_fraction specifies the requested fraction
of holdout observations reserved for fixed testing.

Actual fractions may differ because of class
and group coverage constraints.

## 4. Initial group-separated partition

For each configured seed:

1. Generate an initial group-separated split.
2. Use its training observations as clean training.
3. Use its test observations as the holdout pool.
4. Verify zero group overlap.
5. Preserve original positional row identifiers.

Reuse the existing verified group splitting engine.

## 5. Fixed test construction

Partition the holdout pool into:

- Fixed test observations.
- Candidate overlap observations.

Use deterministic, seeded, group-aware selection.

Every original target class must occur in the fixed test.

Candidate observations must belong to groups
represented in the fixed test.

Where feasible, retain candidate observations
from every fixed-test group.

Groups with only one available observation cannot
supply both fixed-test and candidate observations.

Never duplicate observations to manufacture coverage.

If a valid partition cannot be constructed,
raise a contextual MatchedEvaluationError.

## 6. Class-matched replacement

For each target class:

- Identify eligible overlap candidates.
- Identify clean training observations of that class.
- Select replacement pairs without replacement.
- Preserve the original training class counts.
- Preserve the original training sample count.

Use a deterministic seeded selection procedure.

Replace as many eligible candidate observations
as possible within the available class capacities.

Require at least one actual replacement.

Record eligible, selected and unused candidate counts.

Do not select replacement observations using model
performance, predictions or test scores.

## 7. Experimental conditions

Clean condition:

- Original clean training observations.
- Fixed test observations.
- Zero training-to-test group overlap.

Overlap condition:

- Retained clean training observations.
- Class-matched replacement observations.
- The identical fixed test observations.
- At least one overlapping test group.

Both conditions must contain the same number
of training observations and target class counts.

The fixed test must retain the same row ordering.

## 8. Partition integrity

For every matched partition:

- All original indices must be valid integers.
- No duplicate indices within any partition.
- No training-to-test row overlap.
- Clean training must exclude every fixed-test group.
- Introduced observations must come from eligible candidates.
- Removed observations must come from clean training.
- Removed and introduced class counts must match.
- Retained clean observations must remain unchanged.
- All target classes must occur in both training sets.
- All target classes must occur in the fixed test.
- Unused observations must be explicitly recorded.

Original source row identities must be retained
throughout the experiment.

## 9. Architecture and existing module reuse

Introduce a dedicated matched partition structure.

Do not weaken the complete-partition requirement
in the existing splitting engine.

For each experimental condition:

1. Construct an independent dataset subset containing
   its training observations and fixed test observations.
2. Preserve an explicit original-to-local row mapping.
3. Validate the subset.
4. Construct a complete local SplitResult.
5. Reuse the existing train_model function.
6. Reuse evaluate_predictions.

Use group_separated for the clean local split.

Use the existing overlap-permitting split identifier
for the overlap local split only as an internal adapter.

Do not describe the overlap condition as an actual
stratified random-row sampling procedure.

The public matched result must identify conditions
as clean and overlap.

Local indices must never be confused with original
source indices.

## 10. Model training

For every model and seed:

- Fit a fresh clean-condition pipeline.
- Fit a fresh overlap-condition pipeline.
- Use identical model hyperparameters.
- Use identical preprocessing configuration.
- Fit each scaler exclusively on its own training data.
- Preserve training warnings and convergence status.
- Predict on the identical fixed test observations.

For M models and S seeds:

Matched partitions: S
Model fits: 2 * M * S
Evaluations: 2 * M * S
Comparison pairs: M * S

No hyperparameter tuning is performed.

## 11. Metrics and signed gaps

Primary metric: balanced accuracy.

Secondary metric: accuracy.

Also retain class recall and confusion matrices.

For each model and seed:

gap = overlap_metric - clean_metric

Positive gap:
Higher observed performance in the overlap condition.

Negative gap:
Higher observed performance in the clean condition.

Zero gap:
Absolute difference no greater than 1e-12.

Preserve the original numerical gap.

Report fractions and percentage-point equivalents.

## 12. Aggregation

For each model and metric, report:

- Number of seed-wise comparisons.
- Mean clean performance.
- Mean overlap performance.
- Mean signed gap.
- Population standard deviation of gaps.
- Minimum and maximum gaps.
- Positive, negative and zero gap counts.

Use ddof=0 for descriptive standard deviation.

Do not interpret seed variation as a confidence interval.

## 13. Exposure diagnostics

For every matched partition, record:

- Original dataset size.
- Initial clean training size.
- Initial holdout size.
- Fixed test size.
- Eligible overlap candidate count.
- Actual replacement count.
- Replacement fraction of training observations.
- Clean and overlap training class counts.
- Fixed test class counts.
- Fixed test group count.
- Clean-condition overlapping group count.
- Overlap-condition overlapping group count.
- Fraction of fixed-test groups exposed during training.
- Unused observation counts for both conditions.

Preserve source indices for all partitions.

## 14. Validation and error handling

Validate configuration before model fitting.

Reject:

- Unsupported models or deployment objectives.
- Empty or duplicate model and seed configurations.
- Invalid seed values.
- Invalid fractions.
- Invalid candidate-search limits.
- Missing class coverage.
- Insufficient eligible replacement observations.
- Duplicate or overlapping source rows.
- Inconsistent class counts.
- Invalid model results.

Use MatchedEvaluationError with contextual messages.

Do not silently skip failed configurations.

Preserve underlying exceptions where appropriate.

## 15. Reproducibility and serialization

The same input, configuration and computational
environment must produce the same selected partitions.

Verify repeatability of metrics and predictions.

Runtime measurements are excluded from exact
reproducibility requirements.

Use structured immutable result records where practical.

Provide JSON-compatible serialization.

Retain original fixed-test labels, predictions and
group identifiers for later group-level analysis.

Do not modify the original validated dataset.

## 16. Interpretation and limitations

Identical test observations reduce differences caused
by test-set composition.

Matching training size and class counts improves
experimental control.

However, replacement changes training composition.

Feature distributions, group characteristics and
within-group dependencies can still differ.

The measured gap is not proof of causal leakage.

The overlap condition is an experimental diagnostic,
not an approved deployment evaluation strategy.

Repeated seeds may produce dependent observations.

No statistical significance, confidence interval
or universal reliability threshold is claimed.

## 17. Verification requirements

Before marking the module complete:

- Verify synthetic binary and multiclass datasets.
- Verify exact fixed-test identity.
- Verify class-matched replacements.
- Verify source and local index mappings.
- Verify zero clean-condition group overlap.
- Verify actual overlap-condition group exposure.
- Verify identical training sizes and class counts.
- Verify direct scikit-learn metric calculations.
- Verify deterministic partitions.
- Verify malformed and infeasible input rejection.
- Verify input protection and JSON serialization.
- Verify UCI HAR and Parkinsons experiments.
- Pass all existing regression tests.
- Preserve previous source files and reports.

Historical matched experiments provide context.

Numerical equality with earlier experiments is not
required when partition construction differs.
