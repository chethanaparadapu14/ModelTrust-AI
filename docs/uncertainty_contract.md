# ModelTrust AI - Group-Level Uncertainty Contract

## 1. Objective

Estimate conditional sampling uncertainty in matched
fixed-test performance gaps using paired group bootstrap.

## 2. Supported inputs

- MatchedExperimentResult
- MatchedComparison
- Aligned true labels, predicted labels and group identifiers
- Binary and multiclass classification
- Accuracy and balanced accuracy

## 3. Statistical estimand

Estimate the difference in predictive performance
between two fixed fitted models under empirical
resampling of the observed fixed-test groups.

This analysis does not estimate uncertainty from
retraining, model selection or changing data splits.

## 4. Bootstrap sampling unit

The group is the sampling unit.

For G observed test groups, sample G groups
with replacement in each bootstrap repetition.

All observations within a selected group
must be retained together.

Repeatedly selected groups contribute their
observations according to sampling multiplicity.

Do not treat individual observations within
a group as independent sampling units.

## 5. Paired resampling

Use identical group draws for both clean and
overlapping training conditions.

Preserve the correspondence between actual labels,
clean predictions and overlap predictions.

Do not bootstrap the two conditions independently.

## 6. Metrics

Accuracy is the proportion of correctly
classified observations.

Balanced accuracy is the arithmetic mean
of recall across the original target classes.

Retain observation-weighted accuracy and
class-balanced recall definitions.

Do not silently substitute group-average accuracy.

## 7. Gap definition

For every bootstrap repetition:

gap_pp = 100 * (overlap_score - clean_score)

Positive gaps indicate higher observed performance
under the overlapping training condition.

Negative and zero gaps remain valid outcomes.

## 8. Configuration

Default bootstrap repetitions: 2000
Default confidence level: 0.95
Default bootstrap seed: 42

Supported repetition range: 200 to 20000.

Confidence level must be finite and strictly
between zero and one.

Random seeds must be non-negative integers
within the supported uint32 range.

Reject boolean values as numerical configuration.

## 9. Reproducibility

Use NumPy's explicit random generator.

Derive reproducible bootstrap streams from
the bootstrap seed and experiment split seed.

Use a deterministic group ordering.

Where model comparisons share identical fixed-test
groups and ordering, reuse equivalent group draws.

Do not modify global random state.

## 10. Efficient computation

Aggregate per-group and per-class observation counts,
clean correct counts and overlap correct counts.

Bootstrap multiplicity weights may be applied
to these aggregates instead of physically
duplicating all observations.

Weighted calculations must agree with explicit
group resampling.

## 11. Missing-class bootstrap repetitions

Accuracy remains defined if a bootstrap sample
does not contain every original class.

Balanced accuracy is undefined for this analysis
if any original target class is absent.

Record invalid balanced-accuracy repetitions.

Do not silently average over fewer classes.

Compute balanced-accuracy intervals from valid
repetitions only when at least 95 percent of
requested repetitions are valid.

Otherwise return an inconclusive result with
no balanced-accuracy interval.

Report the valid and invalid repetition counts.

## 12. Confidence interval

Use the percentile bootstrap method.

For confidence level c:

lower quantile = (1 - c) / 2
upper quantile = 1 - lower quantile

For 95 percent confidence, use the 2.5th
and 97.5th percentiles.

Calculate interval endpoints from unrounded
bootstrap gap values.

Report the full-sample observed gap separately.

The bootstrap interval is approximate and
conditional on the fitted models and test design.

## 13. Group support

At least two distinct test groups are necessary
to perform group resampling.

Report:
- Total test observations
- Total test groups
- Minimum and maximum group size
- Distinct groups containing each target class
- Minimum groups per class

Operational caution thresholds for this MVP:
- At least 20 test groups
- At least 10 groups containing each class

These thresholds are configurable in future versions.

They are conservative product heuristics,
not guarantees of statistical validity.

Results below either threshold may receive
exploratory intervals but must be classified
as limited-support and inconclusive.

## 14. Directional interpretation

An interval entirely above zero supports
a positive conditional gap direction.

An interval entirely below zero supports
a negative conditional gap direction.

An interval containing or touching zero is
inconclusive regarding the direction.

Limited group support, insufficient valid
repetitions or degenerate bootstrap distributions
override directional interpretations.

Fewer than 1000 bootstrap repetitions must
also carry an exploratory-only warning.

Do not label a result statistically significant,
causal or universally reliable based on this policy.

## 15. Multiple random seeds

Compute uncertainty separately for every
model and experiment split seed.

Do not pool overlapping test populations as
independent observations.

Do not calculate naive confidence intervals
from the five observed seed-wise gaps.

Across-seed summaries are descriptive only.

## 16. Data integrity

Verify identical fixed-test row ordering,
actual labels and group identifiers.

Validate prediction lengths and known classes.

Reject missing, invalid or non-finite labels
and group identifiers.

Reject duplicate fixed-test observation indices.

Verify observed metrics against stored
predictions before calculating uncertainty.

Do not modify original experiment objects.

## 17. Output requirements

For each model, seed and metric, report:

- Observed clean score
- Observed overlap score
- Observed gap in percentage points
- Bootstrap mean gap
- Bootstrap standard deviation
- Lower and upper interval endpoints
- Requested confidence level
- Requested bootstrap repetitions
- Valid and invalid repetitions
- Test observations and groups
- Class-group coverage
- Interpretation and reliability warnings
- Bootstrap seed and method

Unsupported or undefined quantities must
be represented explicitly, not as fabricated values.

## 18. Computational requirements

No additional model training is required.

No additional model predictions are required.

Consume previously verified matched predictions.

Preserve reproducibility and JSON serialization.

Use bounded memory and avoid unnecessary
resampling of feature matrices.

## 19. Limitations

Group bootstrap requires assumptions about
the relevance and dependence of observed groups.

Predictions from the overlap condition also
depend on training observations of test groups.

Intervals do not capture all sources of model
or deployment uncertainty.

Small group counts can produce unreliable intervals.

Different training compositions may influence
the measured gap.

This is not a clinical validation method,
causal inference procedure or universal trust score.
