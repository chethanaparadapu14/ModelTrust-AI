# Dataset Attribution

ModelTrust AI uses the following public benchmark datasets
for experimental evaluation.

## Human Activity Recognition Using Smartphones

Creators: Jorge Reyes-Ortiz, Davide Anguita, Alessandro
Ghio, Luca Oneto and Xavier Parra (2013).

Repository: UCI Machine Learning Repository.

DOI: https://doi.org/10.24432/C54S4K

Source: https://archive.ics.uci.edu/dataset/240

License: CC BY 4.0 International.

Benchmark adaptation: combine the supplied training and
test observations and use participant identifiers to
compare evaluation protocols.

## Parkinson's Disease Classification

Creators: C. Sakar, Gorkem Serbes, Aysegul Gunduz,
Hatice Nizam and Betul Sakar (2018).

Repository: UCI Machine Learning Repository.

DOI: https://doi.org/10.24432/C5MS4X

Source: https://archive.ics.uci.edu/dataset/470

License: CC BY 4.0 International.

Benchmark adaptation: numerical speech features with
participant identifiers as evaluation groups.

The current benchmark preserves all 756 source observations.

## EMG Data for Gestures

Creators: N. Krilova, I. Kastalskiy, V. Kazantsev,
V.A. Makarov and S. Lobov (2018).

Repository: UCI Machine Learning Repository.

DOI: https://doi.org/10.24432/C5ZP5C

Source: https://archive.ics.uci.edu/dataset/481

License: CC BY 4.0 International.

Benchmark adaptation: prepare a restricted six-class
classification task using 200-observation windows,
excluding one missing target, unmarked observations,
class 7 and incomplete windows.

Extract 40 numerical features from eight EMG channels.

The detailed preparation methodology is documented in
emg_benchmark_contract.md.

## License verification

The official UCI dataset pages were inspected on
22 December 2026.

Each page explicitly identified the dataset license as
Creative Commons Attribution 4.0 International.

License terms:
https://creativecommons.org/licenses/by/4.0/

## Redistribution policy

Raw datasets, derived feature datasets and individual
window provenance are not included in ModelTrust AI
package distributions or the Git repository.

The MIT software license does not replace the licenses
of the original datasets.

Benchmark results do not establish clinical validity,
statistical superiority or guaranteed deployment safety.
