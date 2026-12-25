"""Reproducible model training with train-only preprocessing."""

from dataclasses import dataclass
import inspect
import time
import warnings

import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.exceptions import ConvergenceWarning

from modeltrust.validation import ValidatedDataset
from modeltrust.splitting import SplitResult

from modeltrust.preprocessing import (
    prepare_data,
    create_scaler,
    PreprocessingError,
)


class TrainingError(ValueError):
    """Raised when model training cannot be completed."""


SUPPORTED_MODELS = (
    "logistic_regression",
    "knn",
)


@dataclass(frozen=True)
class TrainingResult:
    """Predictions and diagnostics from one training run."""

    model_name: str
    model_parameters: dict
    preprocessing_parameters: dict

    strategy: str
    random_state: int

    train_samples: int
    test_samples: int

    test_indices: tuple[int, ...]

    y_true: tuple
    y_pred: tuple

    fit_seconds: float
    predict_seconds: float

    training_warnings: tuple[str, ...]
    converged: bool | None


def _create_classifier(model_name, random_state):
    """Construct a fresh supported classifier."""

    if model_name == "logistic_regression":

        parameters = inspect.signature(
            LogisticRegression
        ).parameters

        regularization = (
            {"alpha": 1.0}
            if "alpha" in parameters
            else {"C": 1.0}
        )

        return LogisticRegression(
            **regularization,
            solver="lbfgs",
            max_iter=2000,
            random_state=random_state,
        )

    if model_name == "knn":

        return KNeighborsClassifier(
            n_neighbors=5,
            metric="euclidean",
            weights="uniform",
            algorithm="auto",
            n_jobs=1,
        )

    raise TrainingError(
        f"Unsupported model: {model_name!r}"
    )


def train_model(
    dataset: ValidatedDataset,
    split: SplitResult,
    *,
    model_name: str,
) -> TrainingResult:
    """Fit a fresh pipeline and predict on verified test rows."""

    if not isinstance(model_name, str):
        raise TrainingError(
            "model_name must be a string."
        )

    if model_name not in SUPPORTED_MODELS:
        raise TrainingError(
            f"Unsupported model: {model_name!r}. "
            f"Supported models: {SUPPORTED_MODELS}"
        )

    try:
        prepared = prepare_data(dataset, split)
    except PreprocessingError as exc:
        raise TrainingError(
            f"Data preparation failed: {exc}"
        ) from exc

    classifier = _create_classifier(
        model_name,
        split.random_state,
    )

    if model_name == "knn":
        if len(prepared.X_train) < classifier.n_neighbors:
            raise TrainingError(
                "KNN requires at least "
                f"{classifier.n_neighbors} training observations."
            )

    scaler = create_scaler()

    pipeline = Pipeline([
        ("scaler", scaler),
        ("classifier", classifier),
    ])

    model_parameters = classifier.get_params(
        deep=False
    )

    preprocessing_parameters = scaler.get_params(
        deep=False
    )

    try:
        with warnings.catch_warnings(
            record=True
        ) as captured:

            warnings.simplefilter("always")

            start = time.perf_counter()

            pipeline.fit(
                prepared.X_train,
                prepared.y_train,
            )

            fit_seconds = (
                time.perf_counter() - start
            )

            fitted_scaler = pipeline.named_steps[
                "scaler"
            ]

            if not (
                np.isfinite(fitted_scaler.mean_).all()
                and np.isfinite(fitted_scaler.var_).all()
                and np.isfinite(fitted_scaler.scale_).all()
            ):
                raise TrainingError(
                    "Non-finite preprocessing statistics."
                )

            start = time.perf_counter()

            predictions = pipeline.predict(
                prepared.X_test
            )

            predict_seconds = (
                time.perf_counter() - start
            )

    except TrainingError:
        raise

    except (ValueError, TypeError, FloatingPointError) as exc:
        raise TrainingError(
            f"Model execution failed: {exc}"
        ) from exc

    predictions = np.asarray(predictions)

    if predictions.ndim != 1:
        raise TrainingError(
            "Predictions must be one-dimensional."
        )

    if len(predictions) != len(prepared.y_test):
        raise TrainingError(
            "Prediction count does not match testing rows."
        )

    known_classes = set(
        prepared.y_train.tolist()
    )

    if not set(predictions.tolist()).issubset(
        known_classes
    ):
        raise TrainingError(
            "Predictions contain unknown target classes."
        )

    training_warnings = tuple(
        f"{item.category.__name__}: {item.message}"
        for item in captured
    )

    convergence_warning = any(
        issubclass(
            item.category,
            ConvergenceWarning,
        )
        for item in captured
    )

    converged = (
        not convergence_warning
        if model_name == "logistic_regression"
        else None
    )

    return TrainingResult(
        model_name=model_name,
        model_parameters=model_parameters,
        preprocessing_parameters=preprocessing_parameters,
        strategy=split.strategy,
        random_state=split.random_state,
        train_samples=len(prepared.X_train),
        test_samples=len(prepared.X_test),
        test_indices=prepared.test_indices,
        y_true=tuple(prepared.y_test.tolist()),
        y_pred=tuple(predictions.tolist()),
        fit_seconds=fit_seconds,
        predict_seconds=predict_seconds,
        training_warnings=training_warnings,
        converged=converged,
    )
