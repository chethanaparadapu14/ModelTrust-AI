# ModelTrust AI - Interactive Dashboard Contract

## Objective

Provide a user-friendly interface to the existing
ModelTrust AI evaluation engine.

## Architecture

- React and TypeScript frontend.
- Vite development and build tooling.
- FastAPI backend.
- Existing ModelTrust AI public Python API.
- Local execution initially.

## User workflow

1. Upload a CSV dataset.
2. Preview columns and dataset dimensions.
3. Select target and group columns.
4. Configure supported evaluation options.
5. Run the actual evaluation engine.
6. Review findings and recommendations.
7. Download genuine HTML and JSON reports.

## API endpoints

- GET /api/health
- POST /api/preview
- POST /api/evaluate

## Scope

Numerical binary and multiclass classification.
Evaluation on previously unseen groups.
No regression, multilabel or temporal evaluation.

## Initial resource limits

- Maximum CSV size: 10 MiB.
- Maximum observations: 5000.
- Maximum feature columns: 100.
- Maximum concurrent evaluations: 1.
- Evaluation execution timeout: 120 seconds.

These provisional local MVP limits must be enforced
and tested before declaring implementation complete.

## Privacy and security

- Bind development services to loopback interfaces.
- No external dataset transmission.
- No telemetry.
- No persistent raw dataset storage.
- Clean up temporary files after evaluation.
- Reject oversized or invalid requests.
- Restrict cross-origin and cross-site requests.
- Require a dedicated request header for mutations.
- Do not expose internal exception traces to users.
- Render untrusted text safely.
- Do not insert generated HTML as untrusted page markup.
- No public hosting without a separate security review.

## Evaluation integrity

Use modeltrust.evaluate directly.
Do not duplicate machine learning calculations.
Do not modify the existing runtime engine.
Do not silently discard observations.
Do not fabricate metrics or findings.

## Reporting

Use the actual EvaluationReport output.
Preserve original HTML and JSON report contents.
Present missing evidence and interpretation limitations.
Do not create a universal trust score.

## Verification

- Valid and invalid CSV uploads.
- Resource limit enforcement.
- Target and group selection.
- Backend and API agreement.
- Accurate report downloads.
- Error handling and timeout handling.
- Desktop and mobile frontend checks.
- Independent usability testing.
- Existing 1071-test regression suite.
