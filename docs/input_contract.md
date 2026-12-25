# ModelTrust AI - Dataset Input Contract

## Supported inputs

- Local CSV file or pandas DataFrame.
- Numerical features.
- Binary and multiclass classification.
- Explicit group identifiers.
- Unseen-group deployment evaluation.

## Required parameters

- data: dataset source.
- target: target column name.
- group: group identifier column name.
- objective: deployment objective.

## Optional parameters

- exclude: additional columns excluded from model training.

## Validation requirements

1. Dataset must not be empty.
2. Column names must be unique, non-empty strings.
3. Target and group columns must exist.
4. Target and group columns must be different.
5. Excluded columns must exist.
6. At least one numerical feature must remain.
7. Features must contain finite numerical values.
8. Target and group values must not be missing.
9. Classification requires at least two target classes.
10. Group evaluation requires at least two distinct groups.
11. Target values must represent discrete classes.
12. Group identifiers must be valid scalar values.

## Data protection

- Never modify the caller's original dataset.
- Exclude target and group columns from model features.
- Never silently delete duplicate observations.
- Never silently impute missing values.
- Never silently encode categorical features.
- Report actionable validation errors.

## Deployment objectives

Initially supported: unseen_groups.

Other objectives require separate evaluation protocols
and are not supported by the initial engine.

## Limitations

- Valid group identifiers do not prove correct group semantics.
- Structural validation does not establish split feasibility.
- Class coverage must be checked during split construction.
- Duplicate observations require separate profiling.
- Temporal evaluation is not supported initially.
- Regression and categorical feature encoding are deferred.
- Dataset validity does not guarantee model reliability.

## CSV parsing policy

- CSV files must use UTF-8 encoding and comma delimiters.
- Group identifiers are loaded as text.
- Leading zeros in group identifiers are preserved.
- Literal identifiers such as NA and NULL are preserved.
- Empty fields are treated as missing values.
- Blank group identifiers are rejected.
- Every record must match the header width.
- Malformed CSV quoting is rejected.
- Numeric feature and target types use pandas inference.
- For precise target label types, use a DataFrame.
- CSV files are currently loaded into memory.
