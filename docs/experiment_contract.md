# Multi-Seed Experiment Engine Contract

## 1. Purpose

Provide a reusable orchestration layer connecting
validated datasets, splitting, preprocessing,
model training and classification evaluation.

The engine must not duplicate existing algorithms.

## 2. Proposed public module

src/modeltrust/experiments.py

Proposed interface:

    run_experiment(
        dataset,
        models=("logistic_regression", "knn"),
        seeds=(42, 123, 202, 340, 512),
        test_size=0.30,
        n_candidates=100,
    )

## 3. Input requirements

Dataset:

- Must be a ValidatedDataset instance.
- Must satisfy the existing validation contract.
- Objective must be unseen_groups.
- Dataset identity and group semantics remain
  the caller's responsibility.

Models:

- Nonempty sequence of supported model names.
- Strings must not be treated as sequences.
- Unsupported models must be rejected.
- Duplicate model names must be rejected.
- Preserve caller-specified model order.

Seeds:

- Nonempty sequence of integers.
- Boolean values are not accepted.
- Each seed must be between 0 and 4294967295.
- Duplicate seeds must be rejected.
- Preserve caller-specified seed order.

Test size:

- Finite real number strictly between zero and one.
- Boolean values are not accepted.

Group split candidates:

- Integer between 1 and 10000.
- Boolean values are not accepted.
- Default value: 100.

All configuration values must be validated
before model fitting begins.

## 4. Splitting strategies

The initial engine evaluates both strategies:

- stratified_random_row
- group_separated

The strategy order is fixed.

For every seed, generate one split per strategy.

Reuse each split across all selected models.

Group-separated splits must have zero group overlap.

Random-row overlap must be measured, not assumed.

## 5. Execution order

For every seed:

    For every splitting strategy:

        Generate and verify split.

        For every selected model:

            Train a fresh model.
            Evaluate predictions.
            Store structured run results.

No fitted model or scaler may be reused across runs.

## 6. Configuration counts

For M models and S seeds:

    Number of splits = 2 * S
    Number of model fits = 2 * M * S
    Number of evaluation runs = 2 * M * S

Default configuration:

- Models: 2
- Strategies: 2
- Seeds: 5
- Splits: 10
- Model fits: 20
- Evaluation runs: 20

## 7. Individual run results

Each run must preserve:

- Model name.
- Splitting strategy.
- Random seed.
- Requested and actual test size.
- Training and testing observation counts.
- Training and testing group counts.
- Group overlap diagnostics.
- Model and preprocessing parameters.
- Accuracy and balanced accuracy.
- Class-wise recall and support.
- Confusion matrix.
- Training warnings.
- Convergence status.
- Training and prediction durations.
- Evaluation duration.

Run results must preserve enough information
for subsequent split-sensitivity analysis.

## 8. Experiment result

The structured experiment result must include:

- Normalized experiment configuration.
- Dataset dimensions.
- Ordered collection of individual runs.
- Number of generated splits.
- Number of completed model fits.
- Number of completed evaluations.
- Total runtime.

Provide JSON-compatible serialization.

Ordered collections should use immutable tuples
where practical.

Mutable nested values must not be shared
with caller-owned configuration objects.

## 9. Integrity requirements

- Every expected configuration appears once.
- No duplicate run identifiers.
- Every selected model uses the same partition
  within a seed and splitting strategy.
- Every group-separated run has zero overlap.
- Training and testing observations are disjoint.
- Dataset contents remain unchanged.
- Caller configuration remains unchanged.
- Training warnings remain visible.
- Metric values remain unrounded internally.

## 10. Error handling

Define ExperimentError.

Invalid configurations must fail before fitting.

Expected splitting, training and evaluation errors
must be reported with relevant context:

- Seed.
- Strategy.
- Model, when applicable.
- Failed processing stage.

Preserve the original exception as the cause.

Do not silently skip failed configurations.

Do not return incomplete experiments as successful.

Unexpected programming errors must not be hidden.

## 11. Reproducibility

The same dataset, configuration, software versions
and computational environment should reproduce
the same splits and evaluation metrics.

Runtime measurements are not expected to match.

Historical verification uses:

    OPENBLAS_NUM_THREADS=2
    OMP_NUM_THREADS=2
    MKL_NUM_THREADS=2

The library must not silently change process-wide
computational thread settings.

Cross-platform numerical identity is not guaranteed.

## 12. Scope exclusions

The initial engine does not implement:

- Hyperparameter optimization.
- Parallel experiment execution.
- Model persistence.
- Confidence intervals.
- Statistical significance tests.
- Matched fixed-test experiments.
- Model ranking recommendations.
- HTML report generation.
- Regression or multilabel classification.

These capabilities require separate development
and verification.

## 13. Acceptance criteria

- Configuration validation tests pass.
- Execution counts match expected counts.
- Split reuse is verified.
- Independent direct module comparisons pass.
- Invalid configurations trigger no model fitting.
- Failed runs are not reported as successful.
- JSON serialization succeeds.
- Input datasets and configurations are unchanged.
- Historical metrics reproduce under controlled
  computational settings.
- All previous automated tests continue to pass.
