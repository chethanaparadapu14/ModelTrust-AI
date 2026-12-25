# ModelTrust AI - Reproducible Benchmarks

## Overview

These benchmarks evaluate model reliability for
previously unseen groups.

The reproduction workflow covers:

| Dataset | Samples | Features | Groups | Classes |
|---|---:|---:|---:|---:|
| UCI HAR | 10299 | 561 | 30 | 6 |
| Parkinson's | 756 | 753 | 252 | 2 |
| EMG Gestures | 7049 | 40 | 36 | 6 |

The EMG benchmark uses a restricted six-class
window-based classification task.

## 1. Obtain the datasets

Download the original datasets from their official
UCI Machine Learning Repository pages:

- UCI HAR: https://archive.ics.uci.edu/dataset/240
- Parkinson's: https://archive.ics.uci.edu/dataset/470
- EMG Gestures: https://archive.ics.uci.edu/dataset/481

Dataset attribution and licensing information is
available in [Dataset Attribution](../docs/dataset_attribution.md).

Extract the UCI HAR dataset and Parkinson's CSV.

Retain the original EMG ZIP archive.

The preparation scripts verify historical SHA256
checksums and reject incompatible source files.

## 2. Install ModelTrust AI

From the repository root, create a clean environment.

The following commands are intended for Linux or WSL:

```bash
python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install \
    --constraint ci/constraints-current.txt .
```

## 3. Run benchmark reproduction

Replace the example dataset paths with your actual
local dataset locations.

```bash
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

python benchmarks/reproduce.py \
    --har-dir "/path/to/UCI HAR Dataset" \
    --parkinsons-csv "/path/to/pd_speech_features.csv" \
    --emg-zip "/path/to/emg-dataset.zip" \
    --references benchmarks \
    --output data/processed/reproduction
```

The specified output directory must not already exist.

The workflow performs 120 model fits across three
datasets.

## 4. Reference evidence

The reference files are:

- day14_sensitivity_summary.csv
- day15_matched_summary.csv
- day17_ranking_summary.csv
- day23_emg_benchmark_summary.csv

The reproduction workflow compares 32 aggregate
records across these four files.

## 5. Verified reproduction environment

The initial isolated reproduction was performed using:

- Ubuntu 24.04 under WSL.
- Python 3.12.3.
- ModelTrust AI 0.1.0.dev0.
- NumPy 2.5.5.
- pandas 3.1.2.
- scikit-learn 1.10.0.
- SciPy 1.18.1.

The package was installed from a verified wheel,
outside the development source repository.

## 6. Verified results

| Benchmark | Fields compared | Maximum difference |
|---|---:|---:|
| Split sensitivity | 136 | 0.0 |
| Matched evaluation | 104 | 0.0 |
| Model ranking | 160 | 0.0 |
| EMG evaluation | 64 | 0.0 |
| Total | 464 | 0.0 |

All 32 aggregate records were reproduced exactly
within the tested environment.

The declared absolute numerical tolerance is 1e-10.

See [Verification Evidence](reproduction_verification.json).

This is a recorded developer-run isolated
reproduction, not an independent external researcher
replication.

## 7. Reproduction outputs

The workflow generates four aggregate CSV files
and one verification JSON file.

Raw datasets, prepared feature datasets, individual
predictions and detailed observation provenance
are not exported as public benchmark evidence.

Original source files and reference summaries
remain unchanged.

## 8. Methodology and limitations

See:

- [Benchmark Reproducibility Contract](../docs/benchmark_reproducibility_contract.md)
- [EMG Preparation Contract](../docs/emg_benchmark_contract.md)
- [Compatibility Results](../docs/compatibility_results.md)

Positive evaluation gaps do not independently
prove leakage.

Ranking reversals do not establish statistical
superiority.

Exact numerical agreement across all operating
systems and dependency versions is not guaranteed.

The benchmarks do not establish clinical validity
or deployment safety.
