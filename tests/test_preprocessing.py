"""Tests for verified data preparation and scaling."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from modeltrust.validation import validate_dataset

from modeltrust.splitting import (
    split_random_row,
    split_group_separated,
)

from modeltrust.preprocessing import (
    prepare_data,
    create_scaler,
    PreprocessingError,
)


STRATEGIES = [
    split_random_row,
    split_group_separated,
]


@pytest.fixture
def dataset():
    df = pd.DataFrame({
        "group": np.repeat(np.arange(20), 5),
        "feature_1": np.arange(100, dtype=float),
        "feature_2": np.arange(100, dtype=float) * 1000,
        "constant": np.ones(100),
        "label": [0, 1, 0, 1, 0] * 20,
    })

    return validate_dataset(
        df,
        target="label",
        group="group",
        objective="unseen_groups",
    )


@pytest.mark.parametrize("splitter", STRATEGIES)
def test_partition_alignment(dataset, splitter):
    split = splitter(dataset)
    prepared = prepare_data(dataset, split)

    train = list(split.train_indices)
    test = list(split.test_indices)

    pd.testing.assert_frame_equal(
        prepared.X_train,
        dataset.X.iloc[train],
    )

    pd.testing.assert_frame_equal(
        prepared.X_test,
        dataset.X.iloc[test],
    )

    pd.testing.assert_series_equal(
        prepared.y_train,
        dataset.y.iloc[train],
    )

    pd.testing.assert_series_equal(
        prepared.y_test,
        dataset.y.iloc[test],
    )

    assert prepared.train_indices == split.train_indices
    assert prepared.test_indices == split.test_indices


@pytest.mark.parametrize("splitter", STRATEGIES)
def test_feature_exclusion(dataset, splitter):
    prepared = prepare_data(
        dataset,
        splitter(dataset),
    )

    assert "group" not in prepared.X_train.columns
    assert "label" not in prepared.X_train.columns

    assert list(prepared.X_train.columns) == [
        "feature_1",
        "feature_2",
        "constant",
    ]


@pytest.mark.parametrize("splitter", STRATEGIES)
def test_training_statistics(dataset, splitter):
    prepared = prepare_data(
        dataset,
        splitter(dataset),
    )

    scaler = create_scaler()

    transformed = scaler.fit_transform(
        prepared.X_train
    )

    np.testing.assert_allclose(
        scaler.mean_,
        prepared.X_train.mean().to_numpy(),
    )

    np.testing.assert_allclose(
        scaler.var_,
        prepared.X_train.var(ddof=0).to_numpy(),
    )

    np.testing.assert_allclose(
        transformed.mean(axis=0),
        [0, 0, 0],
        atol=1e-10,
    )

    np.testing.assert_allclose(
        transformed.std(axis=0),
        [1, 1, 0],
        atol=1e-10,
    )


@pytest.mark.parametrize("splitter", STRATEGIES)
def test_test_transform(dataset, splitter):
    prepared = prepare_data(
        dataset,
        splitter(dataset),
    )

    scaler = create_scaler()

    scaler.fit(prepared.X_train)

    mean = scaler.mean_.copy()
    variance = scaler.var_.copy()

    transformed = scaler.transform(
        prepared.X_test
    )

    expected = (
        prepared.X_test.to_numpy() - mean
    ) / scaler.scale_

    np.testing.assert_allclose(
        transformed,
        expected,
    )

    np.testing.assert_array_equal(
        scaler.mean_,
        mean,
    )

    np.testing.assert_array_equal(
        scaler.var_,
        variance,
    )


def test_fresh_scaler():
    first = create_scaler()
    second = create_scaler()

    assert first is not second

    assert not hasattr(first, "mean_")
    assert not hasattr(second, "mean_")


@pytest.mark.parametrize("splitter", STRATEGIES)
def test_independent_copies(dataset, splitter):
    original_X = dataset.X.copy(deep=True)
    original_y = dataset.y.copy(deep=True)

    prepared = prepare_data(
        dataset,
        splitter(dataset),
    )

    prepared.X_train.iloc[0, 0] = -9999
    prepared.X_test.iloc[0, 0] = -8888

    prepared.y_train.iloc[0] = 99
    prepared.y_test.iloc[0] = 88

    pd.testing.assert_frame_equal(
        dataset.X,
        original_X,
    )

    pd.testing.assert_series_equal(
        dataset.y,
        original_y,
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("train_samples", 999),
        ("test_samples", 999),
        ("train_groups", 999),
        ("test_groups", 999),
        ("overlapping_groups", 999),
        ("actual_test_size", 0.99),
        ("test_group_overlap_fraction", 0.99),
        ("train_class_counts", {}),
        ("test_class_counts", {}),
    ],
)
def test_invalid_diagnostics(dataset, field, value):
    split = split_random_row(dataset)

    invalid = replace(
        split,
        **{field: value},
    )

    with pytest.raises(
        PreprocessingError,
        match="diagnostics are inconsistent",
    ):
        prepare_data(dataset, invalid)


def test_invalid_dataset(dataset):
    split = split_random_row(dataset)

    with pytest.raises(
        PreprocessingError,
        match="ValidatedDataset",
    ):
        prepare_data(pd.DataFrame(), split)


def test_invalid_split(dataset):
    with pytest.raises(
        PreprocessingError,
        match="SplitResult",
    ):
        prepare_data(dataset, None)


def test_invalid_strategy(dataset):
    split = split_random_row(dataset)

    invalid = replace(
        split,
        strategy="unknown",
    )

    with pytest.raises(
        PreprocessingError,
        match="Unsupported split strategy",
    ):
        prepare_data(dataset, invalid)


def test_invalid_index_container(dataset):
    split = split_random_row(dataset)

    invalid = replace(
        split,
        train_indices=list(split.train_indices),
    )

    with pytest.raises(
        PreprocessingError,
        match="must be tuples",
    ):
        prepare_data(dataset, invalid)


@pytest.mark.parametrize(
    "bad_index",
    [True, np.bool_(False), 1.5, "1"],
)
def test_invalid_index_type(dataset, bad_index):
    split = split_random_row(dataset)

    invalid = replace(
        split,
        train_indices=(
            bad_index,
            *split.train_indices[1:],
        ),
    )

    with pytest.raises(
        PreprocessingError,
        match="must be integers",
    ):
        prepare_data(dataset, invalid)


def test_overlapping_indices(dataset):
    split = split_random_row(dataset)

    invalid = replace(
        split,
        train_indices=(
            split.test_indices[0],
            *split.train_indices[1:],
        ),
    )

    with pytest.raises(
        PreprocessingError,
        match="rows overlap",
    ):
        prepare_data(dataset, invalid)


@pytest.mark.parametrize(
    "column",
    ["group", "label"],
)
def test_identifier_in_features(dataset, column):
    split = split_random_row(dataset)

    dataset.X[column] = np.arange(
        dataset.n_samples
    )

    with pytest.raises(
        PreprocessingError,
        match="identifier appears",
    ):
        prepare_data(dataset, split)
