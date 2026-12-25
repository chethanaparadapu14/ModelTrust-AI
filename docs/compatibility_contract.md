# ModelTrust AI - Compatibility Testing Contract

## 1. Objective

Verify ModelTrust AI across different supported Python
and runtime dependency configurations.

## 2. Current verified baseline

- Ubuntu 24.04.5 LTS under WSL.
- x86_64 architecture.
- Python 3.12.3.
- NumPy 2.5.5.
- Pandas 3.1.2.
- Scikit-learn 1.10.0.
- 1071 automated tests passing.

## 3. Minimum dependency configuration

Test the declared minimum direct runtime dependencies:

- Python 3.12.3.
- NumPy 1.26.0.
- Pandas 2.2.0.
- Scikit-learn 1.5.0.

Resolve compatible transitive dependencies and record
their exact installed versions.

## 4. Additional Python configurations

Python 3.13 and Python 3.14 are additional candidates.

Each configuration must use dependency versions that
support the selected Python interpreter.

No compatibility claim is permitted before testing.

## 5. Environment isolation

Every additional configuration must use a separate
virtual environment.

Do not downgrade or modify the existing development
environment.

Do not install packages using system-wide pip.

## 6. Installation verification

Install the verified wheel independently.

Verify:

- Package import from the intended environment.
- Installed package identity and version.
- MIT license metadata.
- Runtime dependency consistency.
- Command-line entry point.

## 7. Functional verification

Verify the public Python API and command-line interface
using reproducible synthetic grouped classification data.

Check JSON and HTML exports, recommendation evidence,
input preservation and API/CLI output agreement within
the same environment.

## 8. Regression testing

Execute the existing automated tests in each feasible
configuration.

Do not weaken tests or numerical tolerances simply
to obtain passing compatibility results.

## 9. Numerical reproducibility

Minor numerical differences across dependency versions
may occur.

Distinguish valid numerical variation from actual
incorrectness or unstable behavior.

Exact historical report equality across different
dependency versions is not automatically required.

## 10. Artifact protection

Preserve the existing verified distributions and
historical benchmark reports.

Do not overwrite historical experimental evidence.

## 11. Failure handling

Record the failing environment, dependency versions,
test cases and error messages.

Determine the root cause before changing source code
or supported version requirements.

## 12. Platform limitations

Linux testing under WSL does not establish native
Windows or macOS compatibility.

Untested operating systems and dependency combinations
must remain explicitly unverified.

## 13. Continuous integration

Prepare a reproducible automated testing matrix.

GitHub Actions configuration alone does not establish
successful remote testing.

Only executed and successful jobs count as verified.

## 14. Release requirements

Document the compatibility configurations that pass.

Record known limitations and untested configurations.

Do not claim universal compatibility.

Public publication requires separate approval.
