# ModelTrust AI - Verified Compatibility Results

## Verified environment

Ubuntu 24.04.5 LTS under WSL, x86_64 architecture.

## Compatibility matrix

| Python | NumPy | Pandas | Scikit-learn | Tests |
|---|---|---|---|---|
| 3.12.3 | 2.5.5 | 3.1.2 | 1.10.0 | 1071 passed |
| 3.12.3 | 1.26.0 | 2.2.0 | 1.5.0 | 1071 passed |
| 3.13.18 | 2.5.5 | 3.1.2 | 1.10.0 | 1071 passed |
| 3.14.11 | 2.5.5 | 3.1.2 | 1.10.0 | 1071 passed |

## Regression testing times

- Python 3.12 current dependencies: 30.05 seconds.
- Python 3.12 minimum dependencies: 17.89 seconds.
- Python 3.13 current dependencies: 18.82 seconds.
- Python 3.14 current dependencies: 19.33 seconds.
- Local CI regression reproduction: 19.22 seconds.

These timings describe test-suite execution in the
verified environment, not general product performance.

## Functional verification

The isolated installations verified the Python API,
CLI, HTML and JSON report agreement, recommendation
evidence and original input preservation.

## Minimum dependency warning

Pandas 2.2.0 emitted a PyArrow-related deprecation
warning. All functional and automated tests passed.

## Continuous integration

A six-configuration GitHub Actions workflow is prepared.

The eight-step workflow structure and YAML syntax
were inspected locally.

The current Python 3.12 build, wheel installation,
CLI and regression testing procedure was successfully
reproduced in an isolated local environment.

## Limitations

## Remote compatibility verification - Day 29

GitHub Actions run 51750000514 completed successfully
on commit `7e4efb5` in 1 minute 57 seconds.

| Platform | Python | Dependencies | Result |
|---|---|---|---|
| Ubuntu | 3.12 | Minimum | Passed |
| Ubuntu | 3.12 | Current | Passed |
| Ubuntu | 3.13 | Current | Passed |
| Ubuntu | 3.14 | Current | Passed |
| Windows | 3.12 | Current | Passed |
| macOS | 3.12 | Current | Passed |

All six compatibility jobs completed successfully.

The Windows regression log confirmed 1071 passed in
33.17 seconds, with no failed or skipped tests.

The initial remote run identified a platform-specific
newline conversion issue in a CSV test fixture.
The fixture was corrected to preserve exact newlines.
No runtime evaluation modules were modified.

Individual test counts for the other five remote jobs
have not been separately recorded.

These results apply to the tested configurations only.

## Remaining limitations

Successful tests on the selected dependency versions
do not guarantee compatibility with every possible
dependency combination or future Python version.

The original development environment and historical
package artifacts were preserved.

No new product features or real-world benchmark
performance claims were introduced during this phase.
