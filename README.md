# ModelTrust AI

Deployment-aware machine learning evaluation and model
selection reliability.

ModelTrust AI helps developers compare evaluation
protocols when models must generalize to previously
unseen groups.

## Current capabilities

- Dataset validation and profiling.
- Duplicate and class distribution analysis.
- Random-row and group-separated evaluation.
- Matched fixed-test comparison.
- Multi-seed model evaluation.
- Conditional paired group bootstrap uncertainty.
- Model ranking stability analysis.
- Evidence-based deployment recommendations.
- Standalone HTML and versioned JSON reports.
- Public Python API and command-line interface.

## Supported scope

The current developmental version supports numerical
binary and multiclass classification with group identifiers.

Supported models are logistic regression and K-nearest
neighbors.

Evaluation metrics include accuracy and balanced accuracy.

Regression, temporal evaluation, multilabel classification
and arbitrary external models are not currently supported.

## Local development installation

Requirements: Python 3.12 or later.

From the development repository:

```bash
python -m pip install -e .
```

A locally built wheel can also be installed using:

```bash
python -m pip install ./dist/modeltrust_ai-0.1.0.dev0-py3-none-any.whl
```

The development prerelease is available on [PyPI](https://pypi.org/project/modeltrust-ai/0.1.0.dev0/). Install it with:

    python -m pip install modeltrust-ai==0.1.0.dev0

This is experimental software.

## Quick start with synthetic data

From an isolated Python environment, install this repository:

```bash
python -m pip install .
python examples/generate_usability_fixture.py synthetic.csv
modeltrust evaluate synthetic.csv --target target --group group_id --objective unseen_groups --output report.html --output report.json
```

Open report.html in a browser to inspect the evaluation.

This example uses synthetic data and does not require
downloading any benchmark dataset.

## Input data

Provide a pandas DataFrame or local numerical CSV dataset
containing:

- Numerical feature columns.
- A classification target column.
- A meaningful group identifier column.

For example, multiple observations from one participant
should share the same participant identifier.

The target and group columns are excluded from model
features.

## Python API

```python
from modeltrust import evaluate

report = evaluate(
    "dataset.csv",
    target="label",
    group="subject_id",
    objective="unseen_groups",
)

report.save("report.html")
report.save("report.json")
```

## Command-line interface

```bash
modeltrust evaluate dataset.csv \
    --target label \
    --group subject_id \
    --objective unseen_groups \
    --output report.html \
    --output report.json
```

Both reports are generated from a single evaluation.

Run the following command to inspect available options:

```bash
modeltrust evaluate --help
```

## Reproducibility

The default configuration evaluates two models across
five random seeds using regular and matched evaluation
protocols, requiring 40 model fits.

Explicit seeds and configuration parameters can be
provided through the API and CLI.

## Privacy

Data processing is local.

The current implementation does not require external
AI services or paid APIs.

The standard reports contain evaluation evidence rather
than raw dataset observations.

Review report content before sharing it externally.

## Limitations

Evaluation gaps are descriptive and can reflect
differences in training or test composition.

Positive gaps do not independently prove data leakage.

Bootstrap uncertainty is conditional on the evaluated
models and fixed-test samples.

ModelTrust AI does not certify deployment safety,
clinical validity or statistical model superiority.

Meaningful group identifiers must be supplied by users
with appropriate domain knowledge.

## Real-world benchmarks

| Dataset | Observations | Features | Groups |
|---|---:|---:|---:|
| UCI HAR | 10299 | 561 | 30 |
| Parkinson's Disease Classification | 756 | 753 | 252 |
| EMG Data for Gestures (six classes) | 7049 | 40 | 36 |

Experimental results demonstrate that model performance
and apparent model rankings can depend on the selected
evaluation protocol.

These findings are descriptive and do not independently
establish causation or statistical superiority.

Datasets and their preparation are documented in
[Dataset Attribution](docs/dataset_attribution.md).

## Development status

ModelTrust AI is currently a developmental project.

The public API and CLI have been verified using synthetic
data and three real-world benchmark datasets.

The selected Python 3.12, 3.13 and 3.14 configurations
passed 1071 automated tests under Ubuntu WSL.

Remote GitHub Actions testing passed all six selected
compatibility configurations across Ubuntu, native
Windows and macOS.

Independent usability testing and broader product
validation remain pending.

See [Compatibility Results](docs/compatibility_results.md)
and [Benchmark Summaries](benchmarks/README.md).

## Interactive dashboard

ModelTrust AI also provides an experimental local web
dashboard for interactive reliability evaluation.

Features include CSV upload, evaluation configuration,
performance charts, conditional uncertainty, model
rankings, actionable findings, and HTML/JSON exports.

The dashboard uses the published ModelTrust AI Python
library as its evaluation engine.

See the [dashboard installation guide](dashboard/README.md)
for setup and usage instructions.

The dashboard is intended for local use and has not
been approved for public server deployment.

## License

ModelTrust AI software is licensed under the MIT License.
See [LICENSE](LICENSE) for the license terms.

Third-party dependencies and benchmark datasets retain
their respective licenses and attribution requirements.

The software license does not grant additional rights
over third-party datasets.

The current version remains developmental, and public
release readiness verification is ongoing.

## Reproduce the benchmarks

The benchmark reproduction workflow has been verified using an isolated installed package.

All 32 aggregate records and 464 benchmark fields reproduced with zero numerical difference in the tested environment.

See the [Benchmark Reproduction Guide](benchmarks/README.md).

Independent external usability testing remains pending.

## Public demonstration

[**Visit the live ModelTrust AI demonstration**](https://chethanaparadapu14.github.io/ModelTrust-AI/)

Open `demo/index.html` locally in a web browser to view the product demonstration.

- [Demonstration source](demo/index.html)
- [Synthetic evaluation report](demo/sample_report.html)
- [Machine-readable sample report](demo/sample_report.json)

The demonstration uses genuine synthetic evaluation results and verified aggregate benchmark evidence.

It is a static demonstration, not a hosted file-upload service.
