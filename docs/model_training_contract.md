# ModelTrust AI - Model Training Contract

## Objective

Train reproducible classification models using
verified dataset partitions and train-only
preprocessing.

## Supported inputs

- ValidatedDataset
- SplitResult
- Binary and multiclass classification
- Numerical finite features
- Explicit model identifier

## Supported models

1. logistic_regression
2. knn

## Preprocessing

Both models use StandardScaler inside a
scikit-learn Pipeline.

The scaler must be fitted exclusively on
training observations.

Testing observations must be transformed
using the fitted training statistics.

Target and group identifiers must never
be included as input features.

Constant numerical features are supported.

## Logistic Regression configuration

- L2 regularization
- Regularization strength equivalent to C=1.0
- Use alpha=1.0 when supported
- Otherwise use C=1.0
- Solver: lbfgs
- Maximum iterations: 2000
- Random state: inherited from split
- Class weights: default

Compatibility with older supported
scikit-learn versions must be tested
before public release.

## KNN configuration

- Number of neighbors: 5
- Distance metric: euclidean
- Weights: uniform
- Algorithm: auto
- Parallel jobs: 1

Reject training partitions containing
fewer than five observations.

## Split integrity

Revalidate positional indices before
model fitting.

Verify:

- Non-empty partitions
- Valid integer indices
- No duplicate indices
- No shared training and testing rows
- Complete observation coverage
- All classes present in both partitions
- Zero group overlap for group-separated splits
- Consistent split diagnostics

A split must correspond to the same dataset
and observation ordering used to create it.

Structural verification alone cannot establish
dataset identity.

## Model training

Create a fresh pipeline for every training run.

Fit only on training features and labels.

Do not use testing labels or model performance
to configure preprocessing or model parameters.

Do not reuse fitted estimators across splits.

Do not perform automatic hyperparameter tuning.

## Predictions

Predict exclusively on the selected testing
observations.

Preserve testing index order.

Return one predicted label per testing row.

Predictions must belong to known target classes.

## Training diagnostics

Record:

- Model identifier
- Model configuration
- Preprocessing configuration
- Split strategy
- Random seed
- Training sample count
- Testing sample count
- Testing indices
- True testing labels
- Predicted testing labels
- Training runtime
- Prediction runtime
- Relevant training warnings

## Failure policy

Reject unsupported models and invalid inputs.

Do not silently ignore model-fitting failures.

Logistic Regression convergence warnings
must be surfaced explicitly.

Do not report failed training as successful.

## Reproducibility

Use identical model configurations across
evaluation protocols.

Repeated execution with identical inputs,
seeds and software environments should
produce consistent predictions.

Runtime measurements may differ.

## Data protection

Do not modify original datasets.

Do not modify original split results.

Do not overwrite previous experiments.

## Limitations

- Fixed baseline configurations only
- Numerical classification only
- No automatic feature selection
- No hyperparameter optimization
- No custom user estimators yet
- No model persistence yet
- No regression or temporal evaluation yet

The engine evaluates model reliability.
It does not guarantee optimal model performance.

Evaluation metrics, uncertainty estimation
and model ranking are separate modules.
