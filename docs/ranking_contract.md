# ModelTrust AI — Model Ranking Stability Contract

## 1. Objective

Measure whether observed model rankings change across
evaluation protocols and repeated split seeds.

## 2. Supported inputs

- ExperimentResult
- MatchedExperimentResult

Consume previously evaluated results.
Do not split, fit, predict or bootstrap again.

## 3. Evaluation protocol families

Regular:
- Stratified random-row
- Group-separated

Matched:
- Clean
- Overlap

Analyze each family independently.

## 4. Supported metrics

- Accuracy
- Balanced accuracy

Higher values are better.

Analyze each metric independently.
Use unrounded scores in the range [0, 1].

## 5. Fair model comparison

Models must share identical training and test partitions
within each protocol and seed.

For matched experiments, verify fixed test identities,
true labels, test groups and source row mappings.

Regular protocols may evaluate different test populations.
Do not interpret their differences as causal effects.

## 6. Input completeness

Require at least two unique models and one unique seed.
Require one result per expected model, seed and protocol.
Reject missing, duplicate or unexpected results.

## 7. Metric validation

Reject invalid types, NaN, infinity and out-of-range scores.

## 8. Numerical tie tolerance

Use an absolute score tolerance of 1e-12.
Use no relative tolerance.

This is numerical equivalence, not statistical significance
or practical equivalence.

## 9. Ranking construction

Sort scores in descending order.
Use configured model order for deterministic exact ties.

Construct tied rank groups using the highest score in
each group as its anchor.

Assign competition ranks: 1, 1, 3.

Do not use transitive chaining of near-equal scores.

## 10. Top-ranked model sets

Preserve every model in the first rank group.

Never break a numerical tie to manufacture a single winner.

## 11. Pairwise comparison

For models A and B:

difference = score_A - score_B

Positive beyond tolerance: A ahead.
Negative beyond tolerance: B ahead.
Otherwise: numerical tie.

Report the signed difference in percentage points.

Direct pairwise comparisons are distinct from anchored
rank groups. With three or more near-equal scores, they
need not define identical tie relationships.

## 12. Strict ranking reversal

A strict pairwise reversal occurs when:

- A is ahead under protocol one, and B is ahead under
  protocol two; or vice versa.

A transition involving a numerical tie is not a strict reversal.

## 13. Top-set changes

Classify top-ranked sets as:

- Unchanged: identical model sets
- Disjoint: no common top-ranked model
- Partial change: different sets with shared models

A top-set change is not automatically a strict pairwise reversal.

## 14. Seed-level output

For every seed, metric and protocol, report:

- Model scores
- Model ranks
- Top-ranked models
- Pairwise score differences

For every seed and metric, report:

- Top-set changes across protocols
- Strict pairwise reversals
- Tie transitions

## 15. Descriptive aggregation

Across configured seeds, report:

- Mean score per model and protocol
- Rank groups based on mean scores
- Top-rank frequency per model
- Strict pairwise reversal counts and fractions
- Tie-transition counts
- Top-set change counts

Mean-score rank and seed-wise ranking stability are
different quantities.

## 16. Statistical limitations

Seeds are not independent experimental populations.

Do not infer statistical significance from reversal frequency,
mean-score ranks or numerical ties.

Existing uncertainty intervals describe clean-versus-overlap
gaps, not pairwise superiority between different models.

## 17. Reproducibility and safety

Preserve configured ordering.
Do not mutate input objects.
Do not modify datasets or historical reports.

Return immutable structured results and JSON-compatible
serialization.

Expose contextual validation errors.

## 18. Interpretation

Identify observed model-selection sensitivity.

Do not declare a universal best model.
Do not claim causal effects or deployment guarantees.

Deployment recommendations belong to the next module.

## 19. Verification requirements

Test:

- Stable rankings
- Strict reversals in both directions
- Exact and numerical ties
- Tie transitions
- Multiple models and seeds
- Non-transitive near-ties
- Single seed
- Invalid scores
- Missing and duplicate configurations
- Mismatched partitions
- Deterministic ordering
- Input protection
- JSON serialization
- Independent historical calculations

No new model fits are expected.
