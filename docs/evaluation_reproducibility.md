# Evaluation Reproducibility

## Day 12 verification

The evaluation engine was verified using:

- UCI HAR and Parkinson's classification datasets.
- Logistic regression and K-nearest neighbors.
- Stratified random-row and group-separated splits.
- Random seeds: 42, 123, 202, 340, 512.
- Requested test size: 0.30.
- 40 unique configurations.
- 40 model fits.
- 80 evaluation executions.

## Computational thread settings

The historical comparison with Day 11 requires the
following computational settings:

```bash
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

python -u experiments/15_verify_evaluation.py
```

These settings must be established before Python starts.

## Observed reproducibility issue

The initial Day 12 experiment produced a historical
accuracy mismatch for the first HAR configuration.

Day 12 accuracy: approximately 0.982201.
Day 11 accuracy: approximately 0.982524.

The difference corresponds to one correct prediction
out of 3090 testing observations.

The initial experiment stopped at the historical
consistency assertion.

After restoring the Day 11 thread configuration,
all 40 historical metric comparisons passed.

No model parameters or verification tolerances
were changed during the repair.

This establishes successful reproduction under
the restored computational configuration. It does
not isolate the individual numerical mechanism
responsible for the original mismatch.

## Verified evaluation results

- Reference metric comparisons: 40/40.
- Manual confusion matrix comparisons: 40/40.
- Repeated evaluation comparisons: 40/40.
- Day 11 metric consistency checks: 40/40.
- JSON serialization checks: 40/40.
- Training input protection checks: 40/40.
- Group-separated zero-overlap checks: 20/20.
- Original dataset files unchanged: 7/7.
- Class-wise metric records: 160.
- Class summary records: 32.
- Class recall gap records: 16.

## Limitations

Matching aggregate historical metrics does not
establish identical historical predictions.

Repeated evaluation uses the same training result;
it does not independently retrain the model.

Different hardware, numerical libraries and thread
configurations may affect model fitting.

Class-wise recall gaps are descriptive comparisons,
not causal effects or statistical significance tests.

The current verification covers two datasets and
two classification models.

Extreme numerical labels and very large confusion
matrices require additional verification.
