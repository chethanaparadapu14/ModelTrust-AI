# ModelTrust AI - Public Python API Contract

## 1. Objective

Provide one public entry point for deployment-aware
classification evaluation.

## 2. Public interface

from modeltrust import evaluate

The evaluate function returns an EvaluationReport object.

## 3. Required arguments

- data: CSV path or pandas DataFrame.
- target: Target column name.
- group: Group identifier column name.
- objective: unseen_groups.

## 4. Optional arguments

- exclude: Additional excluded columns.
- dataset_name: Human-readable dataset name.
- models: Logistic regression and KNN by default.
- seeds: 42, 123, 202, 340, 512.
- test_size: 0.30.
- n_candidates: 100.
- fixed_test_fraction: 0.50.
- n_bootstrap: 2000.
- confidence_level: 0.95.
- bootstrap_seed: 42.

## 5. Supported scope

Numerical binary and multiclass classification.
Evaluation for previously unseen groups.
No regression, multilabel or temporal evaluation.

## 6. Execution sequence

1. Validate configuration.
2. Validate dataset.
3. Run regular experiments.
4. Run matched fixed-test experiments.
5. Analyze paired group bootstrap uncertainty.
6. Generate deployment recommendations.
7. Build the versioned report document.
8. Return the evaluation report.

## 7. Module reuse

Reuse existing verified modules.
Do not duplicate sensitivity or ranking calculations
already performed by the recommendation engine.

## 8. Training budget

For M models and S seeds:

Regular model fits = 2 * M * S.
Matched model fits = 2 * M * S.
Total model fits = 4 * M * S.

Default total model fits = 40.

Report rendering must not train models.

## 9. Report interface

The EvaluationReport object provides:

- document
- to_dict()
- to_html()
- to_json()
- save(path)

The save method selects HTML or JSON from the
file extension.

Unsupported extensions must raise a clear error.

## 10. Dataset protection

Never modify the original DataFrame or CSV.
Never silently remove observations.
Never include group identifiers as model features.

## 11. Configuration validation

Reject invalid configuration before expensive
model training wherever possible.

Validate all public arguments.

## 12. Error handling

Provide contextual errors identifying failed stages.
Preserve the original exception as the cause.
Do not silently suppress failures.
Do not return a misleading partial success.

## 13. Evidence provenance

Internally generated evidence must originate from
the same validated dataset and configuration.

Provenance confirmation does not certify the
semantic correctness of user-supplied group IDs.

## 14. Reproducibility

Use explicit random seeds.
Preserve model and seed configuration.
Deterministic reports for equivalent evidence
within the same supported environment.

## 15. Privacy

Process datasets locally.
No external network requests.
Do not export raw observations by default.
No telemetry.

## 16. Reporting limitations

Preserve missing evidence and uncertainty warnings.
Do not claim that positive gaps prove leakage.
Do not claim deployment safety or clinical validity.
Do not claim that observed ranking differences
establish statistical superiority.

## 17. Dependencies

Use existing NumPy, pandas and scikit-learn
dependencies and the Python standard library.

## 18. Verification requirements

- CSV and DataFrame input.
- Valid and invalid configurations.
- Correct module execution order.
- Expected model fit counts.
- Input protection.
- Reproducibility.
- HTML and JSON exports.
- Error propagation.
- Historical benchmark agreement.
- Full regression testing.

## 19. Release status

The public API remains developmental until
integration, packaging and independent usability
verification are complete.
