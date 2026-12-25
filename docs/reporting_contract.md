# ModelTrust AI — Reporting Engine Contract

## 1. Objective

Produce professional, standalone HTML reports and
machine-readable JSON reports from verified evidence.

## 2. Report source

Use RecommendationResult as the canonical reporting input.

Its evidence-linked findings contain dataset diagnostics,
observed scores, signed gaps, uncertainty classifications,
ranking stability and recommended actions.

Do not independently combine unrelated experiment results.

## 3. Dataset identification

Accept a descriptive dataset name from the caller.

Treat the name as display metadata, not proof of identity.

Preserve the deployment objective and provenance limitations.

## 4. Versioned schema

Include a report schema version.

Specify stable field names and deterministic ordering.

## 5. Executive summary

Show the dataset name, supported deployment objective,
recommended protocol, available evidence, missing evidence
and finding counts.

Do not create a universal trust score.

## 6. Dataset diagnostics

Show sample, feature, class and group counts.

Include duplicate, class distribution and group coverage
evidence where available.

## 7. Performance comparisons

Show random-row and group-separated mean scores separately.

Show accuracy and balanced accuracy independently.

Present scores as percentages in HTML and retain unrounded
original values in JSON.

## 8. Signed performance gaps

Clearly label:

Random-row minus group-separated.

Overlap minus clean.

Display signed gaps in percentage points.

Never interpret every positive gap as causal leakage.

## 9. Matched fixed-test evidence

Present clean and overlapping performance and matched gaps.

Explain controlled factors and residual limitations.

## 10. Uncertainty evidence

Display supplied interval endpoints, conditional direction
and upstream warnings.

Clearly mark missing intervals and inconclusive findings.

Do not confuse conditional gap intervals with evidence
of comparative model superiority.

## 11. Ranking stability

Display strict reversals, tie transitions and mean-score rankings.

State the corresponding number of observed comparisons.

Do not infer statistical significance or universal superiority.

## 12. Recommendations

Preserve every evidence-linked finding, including:

- Stable rule ID
- Category
- Attention level
- Evidence
- Interpretation
- Suggested action

## 13. Evidence availability

Identify missing evidence explicitly.

Unavailable values must never be represented as zero.

## 14. Privacy

Do not include raw dataset rows, full partition indices,
per-observation predictions or model files.

Reports contain aggregate evidence and metadata.

Caller-provided names, labels and feature metadata may
still require privacy review before public sharing.

## 15. HTML design

Use a distinct professional visual identity.

Provide readable typography, consistent spacing,
section navigation and responsive layouts.

Use meaningful comparison charts and tables.

## 16. Accessibility

Use semantic headings, table headers, text labels and
readable contrast.

Do not communicate findings using color alone.

Support keyboard navigation and narrow screens.

## 17. Offline operation

HTML reports must work locally without remote fonts,
external charts, JavaScript libraries or internet access.

Avoid unnecessary dependencies.

## 18. Security

Escape user-provided and evidence-derived HTML content.

Do not execute embedded input as markup, scripts or code.

Use non-executable JSON serialization with finite values.

## 19. Determinism

Identical report inputs must produce identical output.

Do not include automatically generated timestamps,
random identifiers or nondeterministic ordering.

## 20. Export behavior

Generate HTML and JSON from the same validated report data.

The rendering functions return strings.

File writing is explicit and must not silently overwrite
historical reports.

## 21. Limitations

Preserve all relevant methodological qualifications.

Reports do not establish production readiness,
causal conclusions, clinical conclusions or guaranteed
future performance.

## 22. Verification

Test:

- Full and partial evidence
- Finding counts and classifications
- Score and gap representation
- Inconclusive and unavailable intervals
- HTML escaping and injection resistance
- JSON serialization
- Deterministic generation
- Input protection
- No raw observation or partition export
- Historical report consistency
- Desktop, mobile and print layout inspection

No additional model training is required.
