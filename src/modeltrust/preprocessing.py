"""Verified data preparation for train-only preprocessing."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler

from modeltrust.validation import ValidatedDataset

from modeltrust.splitting import (
    SplitResult,
    SplitError,
    _validate_configuration,
    _build_split_result,
)


class PreprocessingError(ValueError):
    """Raised when model data cannot be prepared safely."""


@dataclass(frozen=True)
class PreparedData:
    """Verified training and testing partitions."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame

    y_train: pd.Series
    y_test: pd.Series

    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]


def prepare_data(
    dataset: ValidatedDataset,
    split: SplitResult,
) -> PreparedData:
    """Revalidate a split and extract independent partitions."""

    if not isinstance(dataset, ValidatedDataset):
        raise PreprocessingError(
            "Expected a ValidatedDataset."
        )

    if not isinstance(split, SplitResult):
        raise PreprocessingError(
            "Expected a SplitResult."
        )

    if split.strategy not in (
        "stratified_random_row",
        "group_separated",
    ):
        raise PreprocessingError(
            "Unsupported split strategy."
        )

    for indices in (
        split.train_indices,
        split.test_indices,
    ):
        if not isinstance(indices, tuple):
            raise PreprocessingError(
                "Split indices must be tuples."
            )

        if any(
            isinstance(index, (bool, np.bool_))
            or not isinstance(index, Integral)
            for index in indices
        ):
            raise PreprocessingError(
                "Split indices must be integers."
            )

    try:
        _validate_configuration(
            dataset,
            split.requested_test_size,
            split.random_state,
        )

        verified = _build_split_result(
            dataset,
            split.train_indices,
            split.test_indices,
            strategy=split.strategy,
            test_size=split.requested_test_size,
            random_state=split.random_state,
        )

    except SplitError as exc:
        raise PreprocessingError(
            f"Invalid split: {exc}"
        ) from exc

    if verified != split:
        raise PreprocessingError(
            "Split diagnostics are inconsistent "
            "with the dataset."
        )

    if (
        dataset.target in dataset.X.columns
        or dataset.group in dataset.X.columns
    ):
        raise PreprocessingError(
            "Target or group identifier appears "
            "in input features."
        )

    train = list(verified.train_indices)
    test = list(verified.test_indices)

    return PreparedData(
        X_train=dataset.X.iloc[train].copy(deep=True),
        X_test=dataset.X.iloc[test].copy(deep=True),
        y_train=dataset.y.iloc[train].copy(deep=True),
        y_test=dataset.y.iloc[test].copy(deep=True),
        train_indices=verified.train_indices,
        test_indices=verified.test_indices,
    )


def create_scaler() -> StandardScaler:
    """Return a fresh, unfitted numerical scaler."""

    return StandardScaler(
        copy=True,
        with_mean=True,
        with_std=True,
    )
