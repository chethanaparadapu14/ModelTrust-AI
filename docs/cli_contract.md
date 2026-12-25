# ModelTrust AI - Command-Line Interface Contract

## 1. Objective

Provide a local, user-friendly command-line interface
for deployment-aware classification evaluation.

## 2. Command interface

The installed command is modeltrust.

Supported invocation forms:

- modeltrust --help
- modeltrust --version
- modeltrust evaluate --help
- modeltrust evaluate DATA.csv [OPTIONS]
- python -m modeltrust [COMMAND]

## 3. Required evaluation arguments

- Positional input CSV path.
- --target: Target column.
- --group: Group identifier column.
- --objective: unseen_groups.
- --output: Destination report path.

## 4. Optional arguments

- --exclude: Repeatable excluded column name.
- --dataset-name: Human-readable dataset name.
- --models: One or more supported model names.
- --seeds: One or more integer random seeds.
- --test-size: Requested test fraction.
- --n-candidates: Number of split candidates.
- --fixed-test-fraction: Matched test fraction.
- --n-bootstrap: Bootstrap repetition count.
- --confidence-level: Bootstrap confidence level.
- --bootstrap-seed: Bootstrap random seed.

## 5. Default configuration

- Models: logistic_regression and knn.
- Seeds: 42, 123, 202, 340, 512.
- Test size: 0.30.
- Split candidates: 100.
- Fixed test fraction: 0.50.
- Bootstrap repetitions: 2000.
- Confidence level: 0.95.
- Bootstrap seed: 42.

Defaults must remain consistent with the public Python API.

## 6. Supported scope

Numerical binary and multiclass classification for
previously unseen groups.

The CLI accepts local CSV files.

Regression, multilabel and temporal evaluation are
outside the current supported scope.

## 7. Output formats

Support HTML and JSON output through file extensions.

The --output option may be repeated to request both
formats from one evaluation.

Allow at most one destination per supported format.

Reject unsupported or duplicate destinations.

## 8. Input preflight

Before expensive evaluation:

- Confirm that the input is an existing regular file.
- Reject unsupported input extensions.
- Validate required CLI arguments.
- Validate output destinations.
- Reject output paths that resolve to the input file.

The existing public API remains responsible for
dataset and evaluation configuration validation.

## 9. Output protection

Never overwrite an existing destination.

Reject existing files, directories and symbolic links
at requested output paths, including broken symlinks.

Require output parent directories to exist.

Do not silently create directories.

The report writer must retain exclusive creation
protection against files appearing after preflight.

Multi-file exports are not guaranteed to be atomic.
If a later export fails, identify any successfully
written earlier output and return a failure status.

## 10. Execution architecture

1. Parse command-line arguments.
2. Perform filesystem preflight.
3. Call the public evaluate function exactly once.
4. Save each requested report.
5. Report successful output destinations.
6. Return the appropriate exit code.

Do not implement ML algorithms inside the CLI.

## 11. Training budget

The default evaluation requires 40 model fits.

Requesting both HTML and JSON must not double the
number of experiments or model fits.

Help and version commands must not train models.

Invalid preflight arguments must not train models.

## 12. Exit codes

- 0: Successful evaluation, help or version command.
- 1: Dataset, evaluation or report-writing failure.
- 2: Invalid command-line usage or filesystem preflight.

Do not report success after evaluation failure.

## 13. Error handling

Display concise, contextual error messages to stderr.

Expected user errors should not produce a full
Python traceback.

Preserve public API error context.

Unexpected programming errors must not be silently
misrepresented as successful evaluation.

## 14. Console output

Display concise progress and completion information.

Identify generated output paths.

Do not print raw dataset rows or prediction data.

Do not claim clinical validity, statistical superiority
or certified deployment safety.

## 15. Help and version

Use argparse for command parsing and help.

Expose the installed package version through
standard Python package metadata.

Do not duplicate version constants unnecessarily.

## 16. Package entry point

Configure the console script in pyproject.toml:

modeltrust = "modeltrust.cli:main"

Support module execution through __main__.py.

Do not introduce new runtime dependencies.

## 17. Privacy and reproducibility

Process data locally.

No remote APIs, external network requests or telemetry.

Preserve explicit model and random seed configuration.

Do not modify the original dataset.

## 18. Verification requirements

- Help and version commands.
- Valid HTML export.
- Valid JSON export.
- Combined HTML and JSON export.
- Exactly one evaluation call per invocation.
- Invalid input and output paths.
- Unsupported configuration.
- File overwrite protection.
- Contextual error handling.
- Exit status verification.
- Module execution.
- Installed console script execution.
- Real-world benchmark agreement.
- Full regression tests.

## 19. Release status

The CLI remains developmental until verified.

Package build, independent usability testing and
publication readiness remain separate release gates.
