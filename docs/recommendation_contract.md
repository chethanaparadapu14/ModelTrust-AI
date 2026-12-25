# ModelTrust AI — Deployment Recommendation Contract

## 1. Objective

Convert verified evaluation evidence into transparent,
deployment-aware recommendations for ML developers.

## 2. Supported deployment objective

The MVP supports unseen_groups only.

Recommend evaluating generalization to previously unseen
groups using group-separated validation.

Reject unsupported deployment objectives explicitly.

## 3. Inputs

- ValidatedDataset
- Optional ExperimentResult
- Optional MatchedExperimentResult
- Optional UncertaintyResult

Matched evidence requires regular experiment evidence.
Uncertainty evidence requires matched experiment evidence.

Dataset-only analysis remains supported.

## 4. Reuse existing modules

Reuse dataset profiling, duplicate analysis, distribution
analysis, sensitivity and ranking modules.

Do not duplicate their mathematical calculations.

No additional splitting, training, prediction or bootstrap
sampling is performed by the recommendation engine.

## 5. Evidence consistency

Verify dataset dimensions and deployment objective.

Verify experiment row identifiers, group diagnostics and
available class support against the supplied dataset.

Verify matched fixed test labels and groups.

Verify model and seed configurations across experiment
families before combining evidence.

Verify uncertainty identities and observed metrics against
matched comparisons.

## 6. Provenance limitations

Matching dimensions and row diagnostics do not establish
that the exact same feature values were used during training.

Require explicit caller confirmation that all experiment
results came from the supplied dataset snapshot.

If confirmation is missing, report the provenance limitation.

Do not represent caller confirmation as cryptographic proof.

## 7. Recommendation structure

Each finding must include:

- Stable rule identifier
- Category
- Finding level
- Evidence
- Interpretation
- Recommended action

Use immutable structured results and JSON serialization.

## 8. Finding levels

Supported levels:

- information
- review
- warning

These describe recommended attention, not calibrated
probability, severity or deployment risk.

## 9. Evaluation protocol recommendation

For unseen_groups, prioritize group-separated evaluation.

Random-row evaluation may be retained as a diagnostic
comparison but does not alone establish unseen-group
generalization.

Do not select a protocol merely because it gives a lower score.

## 10. Group overlap

Report actual group overlap in random-row evaluation.

For unseen-group deployment, this overlap makes the
random-row result misaligned with the target objective.

Do not claim all group overlap is universally data leakage.

## 11. Duplicate observations

Report duplicate feature patterns, repeated observations,
cross-group patterns and conflicting labels when present.

Recommend investigating their origin.

Do not automatically remove observations.

## 12. Class distribution and group coverage

Report class distribution and majority-class baseline.

Recommend considering balanced accuracy and per-class recall.

If necessary group coverage is absent, warn that valid
group-separated evaluation may be infeasible.

Necessary group coverage is not sufficient proof of feasibility.

## 13. Split sensitivity

Report signed performance gaps separately for accuracy
and balanced accuracy.

Preserve positive, negative and near-zero gaps.

Do not define arbitrary universal severity thresholds.

Different test populations limit interpretation.

## 14. Matched evaluation

Report matched fixed-test differences when available.

Explain which factors were controlled:

- Test observations
- Training size
- Training class composition

Residual composition differences prevent causal conclusions.

## 15. Conditional uncertainty

Preserve the existing uncertainty classifications and warnings.

Limited independent-group support and intervals including
zero must remain inconclusive as categorized upstream.

Do not treat separate gap intervals as evidence of
pairwise model superiority.

## 16. Model ranking stability

Report strict reversals, tie transitions and mean-score ranks.

Flag observed instability without claiming that reversal
frequency estimates a population probability.

Do not interpret zero observed reversals as guaranteed stability.

## 17. Missing evidence

Handle missing optional evidence explicitly.

Recommend suitable additional evaluation.

Never substitute zero values for unavailable evidence.

## 18. Model selection

Do not automatically select a universally best model.

Recommend considering deployment-aligned performance,
class-level behavior, ranking stability and operational needs.

## 19. Prohibited conclusions

Do not generate:

- Universal model trust scores
- Production-readiness guarantees
- Unverified statistical significance
- Causal claims
- Clinical conclusions
- Guaranteed future performance

## 20. Reproducibility

Use deterministic rule ordering.

Preserve input objects and historical reports.

Do not introduce random behavior or external dependencies.

## 21. Verification

Test:

- Dataset-only recommendations
- Supported and unsupported objectives
- Group-overlap diagnostics
- Duplicate and conflicting-label findings
- Class and group coverage
- Positive, negative and zero sensitivity
- Missing matched evidence
- Missing uncertainty evidence
- Inconclusive uncertainty
- Ranking reversals and ties
- Inconsistent evidence rejection
- Unconfirmed provenance
- Input protection
- Reproducibility and JSON serialization
- Historical dataset verification

No additional model training is expected.
