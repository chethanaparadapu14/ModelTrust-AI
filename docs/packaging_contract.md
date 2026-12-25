# ModelTrust AI - Package Distribution Contract

## 1. Objective

Build and verify distributable Python package artifacts
independently of the editable development installation.

## 2. Package identity

Distribution name: modeltrust-ai.
Import package: modeltrust.
Development version: 0.1.0.dev0.
Python requirement: Python 3.12 or later.

## 3. Distribution formats

Generate both:

- Python wheel (.whl).
- Source distribution (.tar.gz).

Artifacts remain developmental and local.

## 4. Build system

Use the existing setuptools build backend.

Use standard Python packaging tools.

Do not introduce additional runtime dependencies.

## 5. Package contents

Include the ModelTrust Python package, necessary
distribution metadata and project README.

Keep runtime modules independent of repository-specific
paths and development-only files.

## 6. Excluded contents

Distribution artifacts must not include:

- Raw or processed benchmark datasets.
- Historical generated reports.
- Experiment scripts.
- Virtual environments.
- Git repository metadata.
- Cached Python files.
- Credentials or environment configuration.
- Development-only test files and documentation.

The complete research repository remains separate
from the minimal distributable package.

## 7. Runtime dependencies

Preserve existing NumPy, pandas and scikit-learn
dependency requirements.

Build tools are development dependencies, not
runtime requirements.

## 8. Metadata

Preserve the package name, description, version,
Python requirement and dependencies.

Include a concise README describing supported use,
installation, API, CLI and limitations.

## 9. Console command

Preserve the installed entry point:

modeltrust = "modeltrust.cli:main"

Support python -m modeltrust.

## 10. License

License selection and verification remain mandatory
before public release.

Do not assume an open-source license from the absence
of a license file.

Local developmental artifacts are not approval
for public distribution.

## 11. Build artifact verification

Inspect wheel and source distribution contents.

Verify package metadata, console entry point,
runtime modules and prohibited file exclusions.

Record artifact sizes and SHA-256 hashes.

Do not claim byte-identical reproducible builds unless
separately verified.

## 12. Isolated installation

Create a separate temporary Python environment.

Install the built wheel without editable installation.

Verify that the imported package originates from the
installed artifact rather than the source repository.

Verify runtime dependencies and executable location.

## 13. Functional verification

From outside the repository:

- Import the public evaluate function.
- Verify the installed package version.
- Execute CLI help and version.
- Evaluate a representative synthetic CSV.
- Generate HTML and JSON reports.
- Verify exported content and input protection.

## 14. Source distribution verification

Inspect the source distribution.

Verify that a wheel can be built from the source
distribution without access to the original repository.

## 15. Previous work protection

Preserve historical source data, reports and verified
development modules.

Repeat the existing automated regression tests.

## 16. Publication restrictions

Do not upload artifacts to PyPI or GitHub releases
during this developmental packaging phase.

Public release requires a suitable license, verified
package naming, privacy review, independent usability
testing, documentation and final readiness approval.
