"""End-to-end tests for reusable splitting strategies."""

import numpy as np
import pandas as pd
import pytest

from modeltrust.validation import validate_dataset

from modeltrust.splitting import (
    split_random_row,
    split_group_separated,
    SplitError,
)


STRATEGIES = [
    split_random_row,
    split_group_separated,
]


def validate(df):
    return validate_dataset(
        df,
        target="label",
        group="group",
        objective="unseen_groups",
    )


@pytest.fixture
def pure_dataset():
    return validate(pd.DataFrame({
        "group": np.repeat(np.arange(20), 5),
        "feature": np.arange(100),
        "label": [0] * 80 + [1] * 20,
    }))


@pytest.fixture
def mixed_dataset():
    return validate(pd.DataFrame({
        "group": np.repeat(np.arange(20), 6),
        "feature": np.arange(120),
        "label": [0, 0, 1, 1, 2, 2] * 20,
    }))


def independently_verify(dataset, result):
    train = list(result.train_indices)
    test = list(result.test_indices)

    assert len(train) == len(set(train))
    assert len(test) == len(set(test))

    assert set(train).isdisjoint(test)

    assert set(train) | set(test) == set(
        range(dataset.n_samples)
    )

    assert result.train_samples == len(train)
    assert result.test_samples == len(test)

    assert result.actual_test_size == pytest.approx(
        len(test) / dataset.n_samples
    )

    train_groups = set(dataset.groups.iloc[train])
    test_groups = set(dataset.groups.iloc[test])

    overlap = train_groups & test_groups

    assert result.train_groups == len(train_groups)
    assert result.test_groups == len(test_groups)
    assert result.overlapping_groups == len(overlap)

    assert result.test_group_overlap_fraction == (
        pytest.approx(len(overlap) / len(test_groups))
    )

    assert set(dataset.y.iloc[train]) == set(dataset.y)
    assert set(dataset.y.iloc[test]) == set(dataset.y)

    assert result.train_class_counts == (
        dataset.y.iloc[train].value_counts().to_dict()
    )

    assert result.test_class_counts == (
        dataset.y.iloc[test].value_counts().to_dict()
    )

    if result.strategy == "group_separated":
        assert not overlap


@pytest.mark.parametrize("splitter", STRATEGIES)
def test_pure_groups(pure_dataset, splitter):
    result = splitter(pure_dataset)

    independently_verify(pure_dataset, result)

    assert result.test_samples == 30


@pytest.mark.parametrize("splitter", STRATEGIES)
def test_mixed_groups(mixed_dataset, splitter):
    result = splitter(mixed_dataset)

    independently_verify(mixed_dataset, result)

    assert result.test_samples == 36


def test_random_stratification(pure_dataset):
    result = split_random_row(pure_dataset)

    assert result.train_class_counts == {0: 56, 1: 14}
    assert result.test_class_counts == {0: 24, 1: 6}


def test_group_separation(pure_dataset):
    result = split_group_separated(pure_dataset)

    assert result.overlapping_groups == 0
    assert result.train_groups + result.test_groups == 20


@pytest.mark.parametrize("splitter", STRATEGIES)
@pytest.mark.parametrize("seed", [42, 123, 202])
def test_reproducibility(mixed_dataset, splitter, seed):
    first = splitter(mixed_dataset, random_state=seed)
    second = splitter(mixed_dataset, random_state=seed)

    assert first == second


@pytest.mark.parametrize("splitter", STRATEGIES)
@pytest.mark.parametrize("fraction", [0.2, 0.4, 0.5])
def test_requested_fraction(mixed_dataset, splitter, fraction):
    result = splitter(
        mixed_dataset,
        test_size=fraction,
    )

    independently_verify(mixed_dataset, result)

    assert result.requested_test_size == fraction
    assert result.actual_test_size == pytest.approx(fraction)


@pytest.mark.parametrize("splitter", STRATEGIES)
@pytest.mark.parametrize(
    "fraction",
    [0, 1, -0.1, True, float("nan"), float("inf"), "0.3"],
)
def test_invalid_fraction(pure_dataset, splitter, fraction):
    with pytest.raises(SplitError, match="test_size"):
        splitter(pure_dataset, test_size=fraction)


@pytest.mark.parametrize("splitter", STRATEGIES)
@pytest.mark.parametrize(
    "seed",
    [-1, True, 1.5, 2**32, "42"],
)
def test_invalid_seed(pure_dataset, splitter, seed):
    with pytest.raises(SplitError, match="random_state"):
        splitter(pure_dataset, random_state=seed)


@pytest.mark.parametrize("splitter", STRATEGIES)
def test_invalid_dataset(splitter):
    with pytest.raises(SplitError, match="ValidatedDataset"):
        splitter(pd.DataFrame())


@pytest.mark.parametrize(
    "candidates",
    [0, -1, True, 1.5, 10001],
)
def test_invalid_candidate_count(pure_dataset, candidates):
    with pytest.raises(SplitError, match="n_candidates"):
        split_group_separated(
            pure_dataset,
            n_candidates=candidates,
        )


def test_unequal_group_sizes():
    dataset = validate(pd.DataFrame([
        {
            "group": f"G{i}",
            "feature": j,
            "label": j % 3,
        }
        for i in range(12)
        for j in range(3 + i * 2)
    ]))

    result = split_group_separated(dataset)

    independently_verify(dataset, result)

    assert abs(result.actual_test_size - 0.3) < 0.05


def test_string_class_labels():
    dataset = validate(pd.DataFrame({
        "group": np.repeat(np.arange(20), 4),
        "feature": np.arange(80),
        "label": ["healthy", "disease"] * 40,
    }))

    for splitter in STRATEGIES:
        result = splitter(dataset)

        independently_verify(dataset, result)

        assert set(result.test_class_counts) == {
            "healthy", "disease"
        }


def test_impossible_group_class_coverage():
    dataset = validate(pd.DataFrame({
        "group": ["A", "A", "B", "B", "C", "C"],
        "feature": np.arange(6),
        "label": [1, 1, 0, 0, 0, 0],
    }))

    with pytest.raises(
        SplitError,
        match="fewer than two groups",
    ):
        split_group_separated(dataset)


def test_impossible_random_stratification():
    dataset = validate(pd.DataFrame({
        "group": ["A", "A", "B", "B", "C", "C"],
        "feature": np.arange(6),
        "label": [1, 0, 0, 0, 0, 0],
    }))

    with pytest.raises(SplitError):
        split_random_row(dataset)


def test_necessary_coverage_not_sufficient():
    # Each class occurs in two groups, but no
    # partition can represent all three classes
    # on both sides.

    dataset = validate(pd.DataFrame({
        "group": ["A", "A", "B", "B", "C", "C"],
        "feature": np.arange(6),
        "label": [0, 1, 1, 2, 0, 2],
    }))

    with pytest.raises(
        SplitError,
        match="No valid group-separated partition",
    ):
        split_group_separated(dataset)


def test_two_mixed_groups():
    dataset = validate(pd.DataFrame({
        "group": ["A", "A", "B", "B"],
        "feature": np.arange(4),
        "label": [0, 1, 0, 1],
    }))

    result = split_group_separated(dataset)

    independently_verify(dataset, result)

    assert result.train_groups == 1
    assert result.test_groups == 1
    assert result.actual_test_size == 0.5


@pytest.mark.parametrize("splitter", STRATEGIES)
def test_no_dataset_mutation(mixed_dataset, splitter):
    original_X = mixed_dataset.X.copy(deep=True)
    original_y = mixed_dataset.y.copy(deep=True)
    original_groups = mixed_dataset.groups.copy(deep=True)

    splitter(mixed_dataset)

    pd.testing.assert_frame_equal(
        mixed_dataset.X, original_X
    )

    pd.testing.assert_series_equal(
        mixed_dataset.y, original_y
    )

    pd.testing.assert_series_equal(
        mixed_dataset.groups, original_groups
    )
