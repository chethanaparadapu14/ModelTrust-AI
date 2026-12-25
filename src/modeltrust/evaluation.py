"""Verified classification evaluation metrics."""

from dataclasses import dataclass, asdict
from numbers import Integral

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    recall_score,
    confusion_matrix,
)

from sklearn.utils.multiclass import type_of_target

from modeltrust.training import TrainingResult


class EvaluationError(ValueError):
    """Raised when evaluation inputs are invalid."""


@dataclass(frozen=True)
class EvaluationResult:
    """Structured classification evaluation results."""

    model_name: str
    strategy: str
    random_state: int

    train_samples: int
    test_samples: int

    accuracy: float
    balanced_accuracy: float

    correct_predictions: int
    incorrect_predictions: int

    class_labels: tuple
    class_recall: tuple[float, ...]
    class_support: tuple[int, ...]
    confusion_matrix: tuple[tuple[int, ...], ...]

    training_warnings: tuple[str, ...]
    converged: bool | None

    def to_dict(self):
        """Return a JSON-compatible dictionary."""

        result = asdict(self)

        result["class_labels"] = list(
            self.class_labels
        )

        result["class_recall"] = list(
            self.class_recall
        )

        result["class_support"] = list(
            self.class_support
        )

        result["confusion_matrix"] = [
            list(row)
            for row in self.confusion_matrix
        ]

        result["training_warnings"] = list(
            self.training_warnings
        )

        return result


def _validate_labels(values, name):
    """Validate discrete numerical or string labels."""

    if not isinstance(values, tuple):
        raise EvaluationError(
            f"{name} must be a tuple."
        )

    if not values:
        raise EvaluationError(
            f"{name} must not be empty."
        )

    normalized = []

    for value in values:

        if isinstance(value, np.generic):
            value = value.item()

        if not isinstance(
            value,
            (str, int, float, bool),
        ):
            raise EvaluationError(
                f"{name} contains an invalid label."
            )

        if isinstance(value, str):

            if not value.strip():
                raise EvaluationError(
                    f"{name} contains a blank label."
                )

        elif isinstance(value, float):

            if not np.isfinite(value):
                raise EvaluationError(
                    f"{name} contains a non-finite label."
                )

            if not value.is_integer():
                raise EvaluationError(
                    f"{name} contains a continuous label."
                )

        normalized.append(value)

    kinds = {
        "string" if isinstance(value, str)
        else "numeric"
        for value in normalized
    }

    if len(kinds) != 1:
        raise EvaluationError(
            f"{name} contains mixed label types."
        )

    try:
        target_type = type_of_target(normalized)

    except (ValueError, TypeError, OverflowError) as exc:
        raise EvaluationError(
            f"{name} contains invalid targets."
        ) from exc

    if target_type not in {
        "binary",
        "multiclass",
    }:
        raise EvaluationError(
            f"{name} must contain discrete "
            "classification targets."
        )

    return tuple(normalized)


def _validate_training_result(result):
    """Verify prediction alignment and classification inputs."""

    if not isinstance(result, TrainingResult):
        raise EvaluationError(
            "Input must be a TrainingResult."
        )

    for name in ("train_samples", "test_samples"):

        value = getattr(result, name)

        if (
            not isinstance(value, Integral)
            or isinstance(value, (bool, np.bool_))
            or value <= 0
        ):
            raise EvaluationError(
                f"{name} must be a positive integer."
            )

    if (
        not isinstance(result.model_name, str)
        or not result.model_name.strip()
    ):
        raise EvaluationError(
            "Invalid model name."
        )

    if (
        not isinstance(result.strategy, str)
        or result.strategy not in (
            "stratified_random_row",
            "group_separated",
        )
    ):
        raise EvaluationError(
            "Unsupported splitting strategy."
        )

    if (
        not isinstance(result.random_state, Integral)
        or isinstance(result.random_state, (bool, np.bool_))
        or not 0 <= result.random_state <= 2**32 - 1
    ):
        raise EvaluationError(
            "Invalid random state."
        )

    if (
        not isinstance(result.training_warnings, tuple)
        or not all(
            isinstance(item, str)
            for item in result.training_warnings
        )
    ):
        raise EvaluationError(
            "Invalid training warnings."
        )

    if (
        result.converged is not None
        and not isinstance(result.converged, bool)
    ):
        raise EvaluationError(
            "Invalid convergence status."
        )

    y_true = _validate_labels(
        result.y_true,
        "Actual labels",
    )

    y_pred = _validate_labels(
        result.y_pred,
        "Predicted labels",
    )

    if len(y_true) != len(y_pred):
        raise EvaluationError(
            "Actual and predicted label counts differ."
        )

    if len(y_true) != result.test_samples:
        raise EvaluationError(
            "Label count does not match test_samples."
        )

    indices = result.test_indices

    if not isinstance(indices, tuple):
        raise EvaluationError(
            "Testing indices must be a tuple."
        )

    if len(indices) != result.test_samples:
        raise EvaluationError(
            "Testing index count does not match test_samples."
        )

    total_samples = (
        int(result.train_samples)
        + int(result.test_samples)
    )

    for index in indices:

        if (
            not isinstance(index, Integral)
            or isinstance(index, (bool, np.bool_))
            or index < 0
            or index >= total_samples
        ):
            raise EvaluationError(
                "Testing indices must be valid "
                "non-negative integers."
            )

    if len(set(indices)) != len(indices):
        raise EvaluationError(
            "Testing indices contain duplicates."
        )

    actual_classes = set(y_true)
    predicted_classes = set(y_pred)

    if len(actual_classes) < 2:
        raise EvaluationError(
            "Actual labels must contain at least two classes."
        )

    if not predicted_classes.issubset(actual_classes):
        raise EvaluationError(
            "Predictions contain unknown classes."
        )

    return y_true, y_pred


def evaluate_predictions(
    result: TrainingResult,
) -> EvaluationResult:
    """Calculate verified classification metrics."""

    y_true, y_pred = _validate_training_result(
        result
    )

    labels = tuple(sorted(set(y_true)))

    n_samples = len(y_true)
    n_classes = len(labels)

    try:

        accuracy = float(
            accuracy_score(
                y_true,
                y_pred,
            )
        )

        balanced_accuracy = float(
            balanced_accuracy_score(
                y_true,
                y_pred,
                adjusted=False,
            )
        )

        recalls = np.asarray(
            recall_score(
                y_true,
                y_pred,
                labels=labels,
                average=None,
                zero_division=0,
            ),
            dtype=float,
        )

        matrix = np.asarray(
            confusion_matrix(
                y_true,
                y_pred,
                labels=labels,
                normalize=None,
            )
        )

    except (ValueError, TypeError, OverflowError) as exc:

        raise EvaluationError(
            f"Metric calculation failed: {exc}"
        ) from exc

    correct = sum(
        actual == predicted
        for actual, predicted in zip(
            y_true,
            y_pred,
        )
    )

    incorrect = n_samples - correct

    # Validate scalar metrics.

    for metric in (
        accuracy,
        balanced_accuracy,
    ):

        if not np.isfinite(metric) or not 0 <= metric <= 1:

            raise EvaluationError(
                "Calculated metric is invalid."
            )

    # Validate class-wise recall.

    if recalls.shape != (n_classes,):

        raise EvaluationError(
            "Class recall shape is invalid."
        )

    if (
        not np.isfinite(recalls).all()
        or np.any(recalls < 0)
        or np.any(recalls > 1)
    ):

        raise EvaluationError(
            "Calculated class recall is invalid."
        )

    # Validate confusion matrix.

    if matrix.shape != (
        n_classes,
        n_classes,
    ):

        raise EvaluationError(
            "Confusion matrix shape is invalid."
        )

    if (
        not np.issubdtype(
            matrix.dtype,
            np.integer,
        )
        or np.any(matrix < 0)
    ):

        raise EvaluationError(
            "Confusion matrix must contain "
            "non-negative integer counts."
        )

    if int(matrix.sum()) != n_samples:

        raise EvaluationError(
            "Confusion matrix total is inconsistent."
        )

    support = matrix.sum(axis=1)

    # Independently count actual class observations.

    label_counts = {
        label: 0
        for label in labels
    }

    for label in y_true:
        label_counts[label] += 1

    expected_support = np.asarray([
        label_counts[label]
        for label in labels
    ])

    if (
        np.any(support <= 0)
        or not np.array_equal(
            support,
            expected_support,
        )
    ):

        raise EvaluationError(
            "Class support is inconsistent."
        )

    diagonal = np.diag(matrix)

    if int(diagonal.sum()) != correct:

        raise EvaluationError(
            "Correct prediction count is inconsistent."
        )

    # Verify mathematical consistency.

    if not np.isclose(
        accuracy,
        correct / n_samples,
        rtol=1e-12,
        atol=1e-12,
    ):

        raise EvaluationError(
            "Accuracy consistency check failed."
        )

    if not np.isclose(
        balanced_accuracy,
        recalls.mean(),
        rtol=1e-12,
        atol=1e-12,
    ):

        raise EvaluationError(
            "Balanced accuracy consistency check failed."
        )

    if not np.allclose(
        recalls,
        diagonal / support,
        rtol=1e-12,
        atol=1e-12,
    ):

        raise EvaluationError(
            "Class recall consistency check failed."
        )

    return EvaluationResult(
        model_name=result.model_name,
        strategy=result.strategy,
        random_state=int(result.random_state),
        train_samples=int(result.train_samples),
        test_samples=int(result.test_samples),
        accuracy=accuracy,
        balanced_accuracy=balanced_accuracy,
        correct_predictions=int(correct),
        incorrect_predictions=int(incorrect),
        class_labels=labels,
        class_recall=tuple(
            float(value)
            for value in recalls
        ),
        class_support=tuple(
            int(value)
            for value in support
        ),
        confusion_matrix=tuple(
            tuple(int(value) for value in row)
            for row in matrix
        ),
        training_warnings=result.training_warnings,
        converged=result.converged,
    )
