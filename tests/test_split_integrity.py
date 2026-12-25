"""Independent tests of split integrity safeguards."""

import numpy as np
import pandas as pd
import pytest

from modeltrust.validation import validate_dataset

from modeltrust.splitting import (
    SplitError,
    _build_split_result,
)


@pytest.fixture
def dataset():
    df = pd.DataFrame({
        "group": [
            "A", "A", "B", "B",
            "C", "C", "D", "D",
        ],
        "feature": list(range(8)),
        "label": [0, 1, 0, 1, 0, 1, 0, 1],
    })

    return validate_dataset(
        df,
        target="label",
        group="group",
        objective="unseen_groups",
    )


def verify(
    dataset,
    train,
    test,
    strategy="group_separated",
):
    return _build_split_result(
        dataset,
        train,
        test,
        strategy=strategy,
        test_size=0.5,
        random_state=42,
    )


def test_valid_group_split(dataset):
    result = verify(
        dataset,
        [0, 1, 2, 3],
        [4, 5, 6, 7],
    )

    assert result.train_samples == 4
    assert result.test_samples == 4
    assert result.train_groups == 2
    assert result.test_groups == 2
    assert result.overlapping_groups == 0
    assert result.test_group_overlap_fraction == 0
    assert result.actual_test_size == 0.5
    assert result.train_class_counts == {0: 2, 1: 2}
    assert result.test_class_counts == {0: 2, 1: 2}


def test_valid_random_split_with_overlap(dataset):
    result = verify(
        dataset,
        [0, 1, 2, 4],
        [3, 5, 6, 7],
        strategy="stratified_random_row",
    )

    assert result.train_groups == 3
    assert result.test_groups == 3
    assert result.overlapping_groups == 2

    assert result.test_group_overlap_fraction == (
        pytest.approx(2 / 3)
    )


@pytest.mark.parametrize(
    "train,test,message",
    [
        (
            [0, 0, 2, 3],
            [4, 5, 6, 7],
            "Duplicate training indices",
        ),
        (
            [0, 1, 2, 3],
            [4, 4, 6, 7],
            "Duplicate testing indices",
        ),
        (
            [0, 1, 2, 3],
            [3, 5, 6, 7],
            "Training and testing rows overlap",
        ),
        (
            [0, 1, 2],
            [4, 5, 6, 7],
            "Split does not cover every observation",
        ),
        (
            [-1, 1, 2, 3],
            [4, 5, 6, 7],
            "Split indices are out of bounds",
        ),
        (
            [0, 1, 2, 3],
            [4, 5, 6, 8],
            "Split indices are out of bounds",
        ),
        (
            [0.0, 1.0, 2.0, 3.0],
            [4, 5, 6, 7],
            "Split indices must be integers",
        ),
        (
            [True, False, True, False],
            [4, 5, 6, 7],
            "Split indices must be integers",
        ),
        (
            [],
            list(range(8)),
            "Training and testing must be non-empty",
        ),
        (
            list(range(8)),
            [],
            "Training and testing must be non-empty",
        ),
        (
            [[0, 1], [2, 3]],
            [4, 5, 6, 7],
            "Split indices must be one-dimensional",
        ),
        (
            [0, 2, 4, 6],
            [1, 3, 5, 7],
            "Training partition lacks target classes",
        ),
        (
            [0, 1, 3, 5, 7],
            [2, 4, 6],
            "Testing partition lacks target classes",
        ),
        (
            [0, 1, 2, 4],
            [3, 5, 6, 7],
            "Group-separated split contains group overlap",
        ),
    ],
)
def test_invalid_partitions(
    dataset,
    train,
    test,
    message,
):
    with pytest.raises(SplitError, match=message):
        verify(dataset, train, test)


def test_numpy_integer_indices(dataset):
    result = verify(
        dataset,
        np.array([0, 1, 2, 3], dtype=np.int32),
        np.array([4, 5, 6, 7], dtype=np.int64),
    )

    assert result.train_indices == (0, 1, 2, 3)
    assert result.test_indices == (4, 5, 6, 7)

    assert all(
        type(i) is int
        for i in result.train_indices
    )


def test_diagnostics_match_original_data(dataset):
    result = verify(
        dataset,
        [0, 1, 2, 3],
        [4, 5, 6, 7],
    )

    train = list(result.train_indices)
    test = list(result.test_indices)

    assert set(train).isdisjoint(test)

    assert set(train) | set(test) == set(
        range(dataset.n_samples)
    )

    assert result.train_class_counts == (
        dataset.y.iloc[train].value_counts().to_dict()
    )

    assert result.test_class_counts == (
        dataset.y.iloc[test].value_counts().to_dict()
    )

    train_groups = set(dataset.groups.iloc[train])
    test_groups = set(dataset.groups.iloc[test])

    assert result.train_groups == len(train_groups)
    assert result.test_groups == len(test_groups)

    assert result.overlapping_groups == len(
        train_groups & test_groups
    )


def test_dataset_unchanged(dataset):
    original_X = dataset.X.copy(deep=True)
    original_y = dataset.y.copy(deep=True)
    original_groups = dataset.groups.copy(deep=True)

    verify(
        dataset,
        [0, 1, 2, 3],
        [4, 5, 6, 7],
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
