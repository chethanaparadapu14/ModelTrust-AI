"""End-to-end tests for reusable model training."""

from dataclasses import replace
import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.exceptions import ConvergenceWarning

from modeltrust.validation import validate_dataset

from modeltrust.splitting import (
    split_random_row,
    split_group_separated,
)

from modeltrust.training import (
    train_model,
    TrainingError,
    SUPPORTED_MODELS,
)


STRATEGIES = [
    split_random_row,
    split_group_separated,
]


@pytest.fixture
def dataset():
    X, y = make_classification(
        n_samples=200,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        random_state=42,
    )

    df = pd.DataFrame(
        X,
        columns=[f"feature_{i}" for i in range(6)],
    )

    df["group"] = np.repeat(np.arange(40), 5)
    df["label"] = y

    return validate_dataset(
        df,
        target="label",
        group="group",
        objective="unseen_groups",
    )


def reference_classifier(name, seed):
    if name == "logistic_regression":
        regularization = (
            {"alpha": 1.0}
            if "alpha" in inspect.signature(
                LogisticRegression
            ).parameters
            else {"C": 1.0}
        )

        return LogisticRegression(
            **regularization,
            solver="lbfgs",
            max_iter=2000,
            random_state=seed,
        )

    return KNeighborsClassifier(
        n_neighbors=5,
        metric="euclidean",
        weights="uniform",
        algorithm="auto",
        n_jobs=1,
    )


@pytest.mark.parametrize("splitter", STRATEGIES)
@pytest.mark.parametrize("model", SUPPORTED_MODELS)
def test_reference_predictions(dataset, splitter, model):
    split = splitter(dataset)

    result = train_model(
        dataset,
        split,
        model_name=model,
    )

    train = list(split.train_indices)
    test = list(split.test_indices)

    reference = Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            reference_classifier(
                model,
                split.random_state,
            ),
        ),
    ])

    reference.fit(
        dataset.X.iloc[train],
        dataset.y.iloc[train],
    )

    expected = reference.predict(
        dataset.X.iloc[test]
    )

    np.testing.assert_array_equal(
        result.y_pred,
        expected,
    )

    assert result.y_true == tuple(
        dataset.y.iloc[test].tolist()
    )

    assert result.test_indices == split.test_indices
    assert result.train_samples == split.train_samples
    assert result.test_samples == split.test_samples

    assert result.fit_seconds >= 0
    assert result.predict_seconds >= 0

    assert result.strategy == split.strategy
    assert result.random_state == split.random_state


@pytest.mark.parametrize("splitter", STRATEGIES)
@pytest.mark.parametrize("model", SUPPORTED_MODELS)
def test_reproducibility(dataset, splitter, model):
    split = splitter(dataset)

    first = train_model(
        dataset,
        split,
        model_name=model,
    )

    second = train_model(
        dataset,
        split,
        model_name=model,
    )

    assert first.y_pred == second.y_pred
    assert first.y_true == second.y_true

    assert (
        first.model_parameters
        == second.model_parameters
    )

    assert (
        first.preprocessing_parameters
        == second.preprocessing_parameters
    )


@pytest.mark.parametrize("splitter", STRATEGIES)
@pytest.mark.parametrize("model", SUPPORTED_MODELS)
def test_actual_scaler_fit(
    dataset,
    splitter,
    model,
    monkeypatch,
):
    split = splitter(dataset)

    observed = []

    original_fit = StandardScaler.fit

    def spy(self, X, *args, **kwargs):
        observed.append(X.copy(deep=True))

        return original_fit(
            self,
            X,
            *args,
            **kwargs,
        )

    monkeypatch.setattr(
        StandardScaler,
        "fit",
        spy,
    )

    train_model(
        dataset,
        split,
        model_name=model,
    )

    assert len(observed) == 1

    pd.testing.assert_frame_equal(
        observed[0],
        dataset.X.iloc[
            list(split.train_indices)
        ],
    )


@pytest.mark.parametrize("model", SUPPORTED_MODELS)
def test_classifier_receives_training_only(
    dataset,
    model,
    monkeypatch,
):
    split = split_group_separated(dataset)

    classifier_type = (
        LogisticRegression
        if model == "logistic_regression"
        else KNeighborsClassifier
    )

    original_fit = classifier_type.fit

    observed = []

    def spy(self, X, y, *args, **kwargs):
        observed.append((
            np.asarray(X).copy(),
            np.asarray(y).copy(),
        ))

        return original_fit(
            self,
            X,
            y,
            *args,
            **kwargs,
        )

    monkeypatch.setattr(
        classifier_type,
        "fit",
        spy,
    )

    train_model(
        dataset,
        split,
        model_name=model,
    )

    assert len(observed) == 1

    train = list(split.train_indices)

    expected_X = StandardScaler().fit_transform(
        dataset.X.iloc[train]
    )

    expected_y = dataset.y.iloc[train].to_numpy()

    np.testing.assert_allclose(
        observed[0][0],
        expected_X,
    )

    np.testing.assert_array_equal(
        observed[0][1],
        expected_y,
    )


@pytest.mark.parametrize("model", SUPPORTED_MODELS)
def test_no_mutation(dataset, model):
    split = split_random_row(dataset)

    original_X = dataset.X.copy(deep=True)
    original_y = dataset.y.copy(deep=True)
    original_groups = dataset.groups.copy(deep=True)

    original_train = split.train_indices
    original_test = split.test_indices

    original_counts = split.train_class_counts.copy()

    train_model(
        dataset,
        split,
        model_name=model,
    )

    pd.testing.assert_frame_equal(
        dataset.X,
        original_X,
    )

    pd.testing.assert_series_equal(
        dataset.y,
        original_y,
    )

    pd.testing.assert_series_equal(
        dataset.groups,
        original_groups,
    )

    assert split.train_indices == original_train
    assert split.test_indices == original_test
    assert split.train_class_counts == original_counts


@pytest.mark.parametrize(
    "model",
    ["unknown", "", "KNN"],
)
def test_unsupported_models(dataset, model):
    with pytest.raises(
        TrainingError,
        match="Unsupported model",
    ):
        train_model(
            dataset,
            split_random_row(dataset),
            model_name=model,
        )


@pytest.mark.parametrize(
    "model",
    [None, 123, True],
)
def test_invalid_model_type(dataset, model):
    with pytest.raises(
        TrainingError,
        match="must be a string",
    ):
        train_model(
            dataset,
            split_random_row(dataset),
            model_name=model,
        )


@pytest.mark.parametrize("model", SUPPORTED_MODELS)
def test_invalid_split(dataset, model):
    split = split_random_row(dataset)

    invalid = replace(
        split,
        train_samples=999,
    )

    with pytest.raises(
        TrainingError,
        match="Data preparation failed",
    ):
        train_model(
            dataset,
            invalid,
            model_name=model,
        )


def test_knn_insufficient_training_rows():
    df = pd.DataFrame({
        "group": ["A", "A", "B", "B"],
        "feature": [0.0, 1.0, 2.0, 3.0],
        "label": [0, 1, 0, 1],
    })

    dataset = validate_dataset(
        df,
        target="label",
        group="group",
        objective="unseen_groups",
    )

    split = split_group_separated(
        dataset,
        test_size=0.5,
    )

    with pytest.raises(
        TrainingError,
        match="at least 5",
    ):
        train_model(
            dataset,
            split,
            model_name="knn",
        )


def test_convergence_warning(dataset, monkeypatch):
    original_fit = LogisticRegression.fit

    def warning_fit(self, X, y, *args, **kwargs):
        result = original_fit(
            self,
            X,
            y,
            *args,
            **kwargs,
        )

        warnings.warn(
            "Simulated convergence warning",
            ConvergenceWarning,
        )

        return result

    monkeypatch.setattr(
        LogisticRegression,
        "fit",
        warning_fit,
    )

    result = train_model(
        dataset,
        split_random_row(dataset),
        model_name="logistic_regression",
    )

    assert result.converged is False

    assert any(
        "Simulated convergence warning" in message
        for message in result.training_warnings
    )


def test_knn_convergence_not_applicable(dataset):
    result = train_model(
        dataset,
        split_random_row(dataset),
        model_name="knn",
    )

    assert result.converged is None


def test_model_failure(dataset, monkeypatch):
    def failed_fit(self, X, y, *args, **kwargs):
        raise ValueError("Simulated fitting failure")

    monkeypatch.setattr(
        LogisticRegression,
        "fit",
        failed_fit,
    )

    with pytest.raises(
        TrainingError,
        match="Simulated fitting failure",
    ):
        train_model(
            dataset,
            split_random_row(dataset),
            model_name="logistic_regression",
        )


@pytest.mark.parametrize(
    "failure",
    ["wrong_count", "wrong_dimension", "unknown_class"],
)
def test_invalid_predictions(
    dataset,
    failure,
    monkeypatch,
):
    def bad_predict(self, X):
        if failure == "wrong_count":
            return np.zeros(len(X) - 1)

        if failure == "wrong_dimension":
            return np.zeros((len(X), 1))

        return np.full(len(X), 999)

    monkeypatch.setattr(
        Pipeline,
        "predict",
        bad_predict,
    )

    with pytest.raises(TrainingError):
        train_model(
            dataset,
            split_random_row(dataset),
            model_name="logistic_regression",
        )


@pytest.mark.parametrize("model", SUPPORTED_MODELS)
def test_multiclass_string_labels(model):
    X, y = make_classification(
        n_samples=240,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        n_classes=3,
        random_state=42,
    )

    df = pd.DataFrame(
        X,
        columns=[f"feature_{i}" for i in range(6)],
    )

    df["group"] = np.repeat(np.arange(40), 6)

    df["label"] = [
        f"class_{label}"
        for label in y
    ]

    dataset = validate_dataset(
        df,
        target="label",
        group="group",
        objective="unseen_groups",
    )

    result = train_model(
        dataset,
        split_group_separated(dataset),
        model_name=model,
    )

    assert set(result.y_true) == {
        "class_0",
        "class_1",
        "class_2",
    }

    assert set(result.y_pred).issubset(
        set(result.y_true)
    )

    assert len(result.y_pred) == result.test_samples
