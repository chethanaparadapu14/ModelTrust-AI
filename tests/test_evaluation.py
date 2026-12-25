"""Comprehensive tests for classification evaluation."""

import copy
import json
from dataclasses import replace, FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from sklearn.datasets import make_classification

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    recall_score,
    confusion_matrix,
)

import modeltrust.evaluation as evaluation

from modeltrust.evaluation import (
    evaluate_predictions,
    EvaluationResult,
    EvaluationError,
)

from modeltrust.training import (
    TrainingResult,
    train_model,
    SUPPORTED_MODELS,
)

from modeltrust.validation import validate_dataset

from modeltrust.splitting import (
    split_random_row,
    split_group_separated,
)


def make_result(y_true, y_pred):
    n = len(y_true)

    return TrainingResult(
        model_name="logistic_regression",
        model_parameters={},
        preprocessing_parameters={},
        strategy="group_separated",
        random_state=42,
        train_samples=100,
        test_samples=n,
        test_indices=tuple(range(n)),
        y_true=tuple(y_true),
        y_pred=tuple(y_pred),
        fit_seconds=0.0,
        predict_seconds=0.0,
        training_warnings=(),
        converged=True,
    )


@pytest.fixture
def valid_result():
    return make_result(
        [0, 0, 1, 1],
        [0, 1, 1, 1],
    )


KNOWN_CASES = [
    pytest.param(
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        [0, 1],
        [[2, 0], [0, 2]],
        id="perfect",
    ),
    pytest.param(
        [0, 0, 1, 1],
        [1, 1, 0, 0],
        [0, 1],
        [[0, 2], [2, 0]],
        id="completely_incorrect",
    ),
    pytest.param(
        [0] * 90 + [1] * 10,
        [0] * 100,
        [0, 1],
        [[90, 0], [10, 0]],
        id="imbalanced",
    ),
    pytest.param(
        [0, 0, 1, 1, 2, 2],
        [0, 1, 1, 1, 2, 0],
        [0, 1, 2],
        [[1, 1, 0], [0, 2, 0], [1, 0, 1]],
        id="multiclass",
    ),
    pytest.param(
        ["B", "A", "B", "A"],
        ["B", "B", "B", "A"],
        ["A", "B"],
        [[1, 1], [0, 2]],
        id="string_labels",
    ),
    pytest.param(
        [30, 10, 20, 30, 10, 20],
        [30, 10, 10, 20, 10, 20],
        [10, 20, 30],
        [[2, 0, 0], [1, 1, 0], [0, 1, 1]],
        id="nonconsecutive_labels",
    ),
    pytest.param(
        [0, 0, 1, 1, 2, 2],
        [0, 0, 0, 0, 0, 0],
        [0, 1, 2],
        [[2, 0, 0], [2, 0, 0], [2, 0, 0]],
        id="unpredicted_classes",
    ),
    pytest.param(
        [-2, -2, 5, 5],
        [-2, 5, 5, 5],
        [-2, 5],
        [[1, 1], [0, 2]],
        id="negative_class_labels",
    ),
    pytest.param(
        [0.0, 0.0, 1.0, 1.0],
        [0.0, 1.0, 1.0, 1.0],
        [0.0, 1.0],
        [[1, 1], [0, 2]],
        id="integer_valued_float_labels",
    ),
    pytest.param(
        [False, False, True, True],
        [False, True, True, True],
        [False, True],
        [[1, 1], [0, 2]],
        id="boolean_labels",
    ),
]


@pytest.mark.parametrize(
    "actual,predicted,labels,expected_matrix",
    KNOWN_CASES,
)
def test_known_answers(
    actual,
    predicted,
    labels,
    expected_matrix,
):
    result = evaluate_predictions(
        make_result(actual, predicted)
    )

    matrix = np.asarray(expected_matrix)

    support = matrix.sum(axis=1)

    recall = np.diag(matrix) / support

    assert isinstance(result, EvaluationResult)

    assert result.class_labels == tuple(labels)

    np.testing.assert_array_equal(
        result.confusion_matrix,
        matrix,
    )

    np.testing.assert_array_equal(
        result.class_support,
        support,
    )

    np.testing.assert_allclose(
        result.class_recall,
        recall,
    )

    np.testing.assert_allclose(
        result.accuracy,
        np.trace(matrix) / matrix.sum(),
    )

    np.testing.assert_allclose(
        result.balanced_accuracy,
        recall.mean(),
    )

    assert result.correct_predictions == int(
        np.trace(matrix)
    )

    assert result.incorrect_predictions == (
        len(actual) - np.trace(matrix)
    )


@pytest.mark.parametrize(
    "actual,predicted,labels,expected_matrix",
    KNOWN_CASES,
)
def test_json_serialization(
    actual,
    predicted,
    labels,
    expected_matrix,
):
    result = evaluate_predictions(
        make_result(actual, predicted)
    )

    payload = result.to_dict()

    restored = json.loads(
        json.dumps(payload, allow_nan=False)
    )

    assert restored == payload

    assert isinstance(
        payload["class_labels"],
        list,
    )

    assert isinstance(
        payload["class_recall"],
        list,
    )

    assert isinstance(
        payload["class_support"],
        list,
    )

    assert all(
        isinstance(row, list)
        for row in payload["confusion_matrix"]
    )


@pytest.mark.parametrize(
    "invalid",
    [None, {}, [], "invalid", 123],
)
def test_invalid_input_type(invalid):
    with pytest.raises(
        EvaluationError,
        match="TrainingResult",
    ):
        evaluate_predictions(invalid)


@pytest.mark.parametrize(
    "field,value",
    [
        ("train_samples", 0),
        ("train_samples", -1),
        ("train_samples", True),
        ("train_samples", 10.5),
        ("test_samples", 0),
        ("test_samples", -1),
        ("test_samples", False),
        ("test_samples", 4.0),
        ("test_samples", 99),
        ("model_name", ""),
        ("model_name", "   "),
        ("model_name", None),
        ("strategy", "unknown"),
        ("strategy", None),
        ("strategy", np.array(["invalid"])),
        ("random_state", -1),
        ("random_state", 2**32),
        ("random_state", True),
        ("random_state", 42.5),
        ("training_warnings", ["warning"]),
        ("training_warnings", (123,)),
        ("converged", "True"),
        ("converged", 1),
    ],
)
def test_invalid_metadata(
    valid_result,
    field,
    value,
):
    invalid = replace(
        valid_result,
        **{field: value},
    )

    with pytest.raises(EvaluationError):
        evaluate_predictions(invalid)


@pytest.mark.parametrize(
    "field,value",
    [
        ("y_true", []),
        ("y_true", ()),
        ("y_pred", ()),
        ("y_pred", [0, 1, 1, 1]),
        ("y_pred", (0, 1)),
        ("y_true", (0, 1, None, 1)),
        ("y_true", (0, 1, np.nan, 1)),
        ("y_true", (0, 1, np.inf, 1)),
        ("y_true", (0, 1, -np.inf, 1)),
        ("y_true", (0, 1, 0.5, 1)),
        ("y_true", (0, 1, "A", 1)),
        ("y_true", (0, 1, complex(1, 2), 1)),
        ("y_true", (0, 1, pd.NA, 1)),
        ("y_true", ((0,), (1,), (0,), (1,))),
        ("y_true", ("A", "B", "", "B")),
        ("y_true", ("A", "B", "   ", "B")),
        ("y_true", (0, 0, 0, 0)),
        ("y_pred", (0, 1, 2, 1)),
        ("y_pred", ("0", "1", "1", "1")),
        ("y_pred", (0, 1, None, 1)),
        ("y_pred", (0, 1, np.nan, 1)),
        ("y_pred", (0, 1, 0.5, 1)),
    ],
)
def test_invalid_labels(
    valid_result,
    field,
    value,
):
    invalid = replace(
        valid_result,
        **{field: value},
    )

    with pytest.raises(EvaluationError):
        evaluate_predictions(invalid)


@pytest.mark.parametrize(
    "indices",
    [
        [0, 1, 2, 3],
        (),
        (0, 1, 2),
        (0, 0, 2, 3),
        (-1, 1, 2, 3),
        (104, 1, 2, 3),
        (True, 1, 2, 3),
        (np.bool_(False), 1, 2, 3),
        (0.0, 1, 2, 3),
        ("0", 1, 2, 3),
        ((0,), 1, 2, 3),
    ],
)
def test_invalid_testing_indices(
    valid_result,
    indices,
):
    invalid = replace(
        valid_result,
        test_indices=indices,
    )

    with pytest.raises(EvaluationError):
        evaluate_predictions(invalid)


def test_numpy_scalar_normalization():
    trained = make_result(
        [
            np.int64(0),
            np.int64(0),
            np.int64(1),
            np.int64(1),
        ],
        [
            np.int64(0),
            np.int64(1),
            np.int64(1),
            np.int64(1),
        ],
    )

    trained = replace(
        trained,
        random_state=np.int64(42),
        train_samples=np.int64(100),
        test_samples=np.int64(4),
        test_indices=tuple(
            np.int64(i)
            for i in range(4)
        ),
    )

    result = evaluate_predictions(trained)

    assert all(
        type(label) is int
        for label in result.class_labels
    )

    assert type(result.random_state) is int
    assert type(result.train_samples) is int
    assert type(result.test_samples) is int

    json.dumps(
        result.to_dict(),
        allow_nan=False,
    )


def test_warning_preservation(valid_result):
    trained = replace(
        valid_result,
        training_warnings=(
            "ConvergenceWarning: simulated warning",
        ),
        converged=False,
    )

    result = evaluate_predictions(trained)

    assert result.converged is False

    assert (
        result.training_warnings
        == trained.training_warnings
    )

    assert (
        result.to_dict()["training_warnings"]
        == list(trained.training_warnings)
    )


def test_knn_convergence_status(valid_result):
    trained = replace(
        valid_result,
        model_name="knn",
        converged=None,
    )

    result = evaluate_predictions(trained)

    assert result.model_name == "knn"
    assert result.converged is None


def test_metadata_preservation(valid_result):
    result = evaluate_predictions(valid_result)

    for field in [
        "model_name",
        "strategy",
        "random_state",
        "train_samples",
        "test_samples",
        "training_warnings",
        "converged",
    ]:
        assert getattr(result, field) == getattr(
            valid_result,
            field,
        )


def test_input_protection(valid_result):
    original = copy.deepcopy(valid_result)

    evaluate_predictions(valid_result)

    assert valid_result == original


def test_immutable_result(valid_result):
    result = evaluate_predictions(valid_result)

    with pytest.raises(FrozenInstanceError):
        result.accuracy = 0.0

    assert isinstance(result.class_labels, tuple)
    assert isinstance(result.class_recall, tuple)
    assert isinstance(result.class_support, tuple)

    assert isinstance(
        result.confusion_matrix,
        tuple,
    )

    assert all(
        isinstance(row, tuple)
        for row in result.confusion_matrix
    )


def test_dictionary_independence(valid_result):
    result = evaluate_predictions(valid_result)

    payload = result.to_dict()

    payload["class_labels"][0] = 999
    payload["class_recall"][0] = 999
    payload["class_support"][0] = 999
    payload["confusion_matrix"][0][0] = 999
    payload["training_warnings"].append("changed")

    assert result.class_labels == (0, 1)
    assert result.class_recall == (0.5, 1.0)
    assert result.class_support == (2, 2)
    assert result.confusion_matrix == ((1, 1), (0, 2))
    assert result.training_warnings == ()


@pytest.mark.parametrize(
    "metric,value",
    [
        ("accuracy_score", np.nan),
        ("accuracy_score", np.inf),
        ("accuracy_score", -0.1),
        ("accuracy_score", 1.1),
        ("accuracy_score", 0.25),
        ("balanced_accuracy_score", np.nan),
        ("balanced_accuracy_score", -0.1),
        ("balanced_accuracy_score", 1.1),
        ("balanced_accuracy_score", 0.25),
        ("recall_score", np.array([1.0])),
        ("recall_score", np.array([np.nan, 1.0])),
        ("recall_score", np.array([-0.1, 1.0])),
        ("recall_score", np.array([0.5, 1.1])),
        ("recall_score", np.array([1.0, 0.5])),
        ("confusion_matrix", np.array([[4]])),
        (
            "confusion_matrix",
            np.array([[1.0, 1.0], [0.0, 2.0]]),
        ),
        (
            "confusion_matrix",
            np.array([[-1, 3], [0, 2]]),
        ),
        (
            "confusion_matrix",
            np.array([[1, 1], [0, 3]]),
        ),
        (
            "confusion_matrix",
            np.array([[1, 0], [1, 2]]),
        ),
        (
            "confusion_matrix",
            np.array([[2, 0], [0, 2]]),
        ),
    ],
)
def test_metric_consistency_failures(
    valid_result,
    metric,
    value,
    monkeypatch,
):
    def invalid_metric(*args, **kwargs):
        return value

    monkeypatch.setattr(
        evaluation,
        metric,
        invalid_metric,
    )

    with pytest.raises(EvaluationError):
        evaluate_predictions(valid_result)


@pytest.mark.parametrize(
    "metric",
    [
        "accuracy_score",
        "balanced_accuracy_score",
        "recall_score",
        "confusion_matrix",
    ],
)
def test_metric_execution_failure(
    valid_result,
    metric,
    monkeypatch,
):
    def failed_metric(*args, **kwargs):
        raise ValueError("Simulated metric failure")

    monkeypatch.setattr(
        evaluation,
        metric,
        failed_metric,
    )

    with pytest.raises(
        EvaluationError,
        match="Simulated metric failure",
    ):
        evaluate_predictions(valid_result)


@pytest.mark.parametrize(
    "seed",
    [42, 123, 202, 340, 512],
)
@pytest.mark.parametrize(
    "n_classes",
    [2, 3, 6],
)
def test_randomized_metric_comparison(
    seed,
    n_classes,
):
    rng = np.random.default_rng(seed)

    actual = np.concatenate([
        np.arange(n_classes),
        rng.integers(
            0,
            n_classes,
            size=200,
        ),
    ])

    predicted = rng.integers(
        0,
        n_classes,
        size=len(actual),
    )

    trained = make_result(
        actual,
        predicted,
    )

    result = evaluate_predictions(trained)

    labels = list(range(n_classes))

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=labels,
    )

    np.testing.assert_allclose(
        result.accuracy,
        accuracy_score(actual, predicted),
    )

    np.testing.assert_allclose(
        result.balanced_accuracy,
        balanced_accuracy_score(actual, predicted),
    )

    np.testing.assert_allclose(
        result.class_recall,
        recall_score(
            actual,
            predicted,
            labels=labels,
            average=None,
            zero_division=0,
        ),
    )

    np.testing.assert_array_equal(
        result.confusion_matrix,
        matrix,
    )

    np.testing.assert_array_equal(
        result.class_support,
        matrix.sum(axis=1),
    )


@pytest.mark.parametrize(
    "splitter",
    [
        split_random_row,
        split_group_separated,
    ],
)
@pytest.mark.parametrize(
    "model",
    SUPPORTED_MODELS,
)
@pytest.mark.parametrize(
    "n_classes",
    [2, 3],
)
def test_end_to_end_integration(
    splitter,
    model,
    n_classes,
):
    X, y = make_classification(
        n_samples=240,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        n_classes=n_classes,
        random_state=42,
    )

    df = pd.DataFrame(
        X,
        columns=[
            f"feature_{i}"
            for i in range(6)
        ],
    )

    df["group"] = np.repeat(
        np.arange(40),
        6,
    )

    df["label"] = [
        f"class_{value}"
        for value in y
    ]

    dataset = validate_dataset(
        df,
        target="label",
        group="group",
        objective="unseen_groups",
    )

    split = splitter(dataset)

    trained = train_model(
        dataset,
        split,
        model_name=model,
    )

    result = evaluate_predictions(trained)

    labels = sorted(set(trained.y_true))

    matrix = confusion_matrix(
        trained.y_true,
        trained.y_pred,
        labels=labels,
    )

    np.testing.assert_allclose(
        result.accuracy,
        accuracy_score(
            trained.y_true,
            trained.y_pred,
        ),
    )

    np.testing.assert_allclose(
        result.balanced_accuracy,
        balanced_accuracy_score(
            trained.y_true,
            trained.y_pred,
        ),
    )

    np.testing.assert_allclose(
        result.class_recall,
        recall_score(
            trained.y_true,
            trained.y_pred,
            labels=labels,
            average=None,
            zero_division=0,
        ),
    )

    np.testing.assert_array_equal(
        result.confusion_matrix,
        matrix,
    )

    np.testing.assert_array_equal(
        result.class_support,
        matrix.sum(axis=1),
    )

    assert result.class_labels == tuple(labels)

    assert result.test_samples == split.test_samples

    assert (
        result.correct_predictions
        + result.incorrect_predictions
        == result.test_samples
    )

    assert result.strategy == split.strategy
    assert result.model_name == model
