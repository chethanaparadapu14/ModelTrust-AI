# ModelTrust AI - Splitting Contract

## Objective

Evaluate classification models under random-row and
group-separated evaluation protocols.

## Supported input

- ValidatedDataset
- Binary or multiclass classification
- Explicit group identifiers
- Deployment objective: unseen_groups

## Supported strategies

1. stratified_random_row
2. group_separated

Matched fixed-test evaluation is a later module.

## Configuration

- Default test_size: 0.30
- Default random_state: 42
- Test size must be strictly between zero and one.
- Random seed must be a valid non-negative integer.

## Random-row strategy

Use stratified random sampling of observations.

Group overlap is permitted but must be measured.

## Group-separated strategy

Entire groups must belong exclusively to training
or testing.

For single-class groups, consider stratified
sampling at group level.

For mixed-class groups, evaluate group-aware
candidate partitions.

Candidate selection must not use model performance.

The requested test fraction refers to the desired
fraction of observations. Actual fractions may
differ because groups cannot be divided.

## Mandatory split integrity

- Non-empty training and testing partitions.
- Valid integer positional indices.
- No duplicate indices within either partition.
- No shared row indices between partitions.
- All observations assigned exactly once.
- All target classes represented in both partitions.
- Zero group overlap for group-separated evaluation.
- Reproducibility under identical inputs and seed.
- No modification of original observations.

## Split diagnostics

- Training and testing sample counts.
- Requested and actual test fractions.
- Training and testing group counts.
- Number of overlapping groups.
- Fraction of test groups also present in training.
- Class counts for each partition.
- Strategy and random seed.

## Failure policy

Do not silently fall back to an invalid split.

If a valid partition cannot be found, return
an informative error.

Necessary class-group coverage does not guarantee
that a feasible partition exists.

Failure of a bounded candidate search does not
prove mathematical infeasibility.

## Limitations

- Group-separated evaluation is appropriate for
  unseen-group deployment objectives.
- Group separation does not guarantee the absence
  of every form of data leakage.
- Temporal and regression splitting are deferred.
- Different test populations may affect performance
  comparisons.
- Matched fixed-test analysis is developed separately.
