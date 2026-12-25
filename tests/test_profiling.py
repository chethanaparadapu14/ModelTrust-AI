"""Automated tests for dataset profiling modules."""

import json

import pandas as pd
import pytest

from modeltrust.validation import validate_dataset
from modeltrust.profiling import profile_dataset
from modeltrust.duplicates import analyze_duplicates
from modeltrust.distribution import analyze_distribution


def validate(df):
    return validate_dataset(
        df,
        target="label",
        group="group",
        objective="unseen_groups",
    )


@pytest.fixture
def dataset():
    return pd.DataFrame({
        "group": ["A", "A", "A", "B", "B", "C"],
        "feature": [1, 2, 3, 4, 5, 6],
        "constant": [9, 9, 9, 9, 9, 9],
        "label": [0, 0, 1, 0, 1, 1],
    })


@pytest.fixture
def duplicates():
    return pd.DataFrame({
        "group": ["A", "A", "B", "C", "C", "D", "E"],
        "feature": [10, 10, 10, 20, 20, 30, 40],
        "label": [0, 0, 0, 0, 1, 1, 1],
    })


def test_dataset_dimensions(dataset):
    result = profile_dataset(validate(dataset))

    assert result.n_samples == 6
    assert result.n_features == 2
    assert result.n_classes == 2
    assert result.n_groups == 3


def test_feature_ratio(dataset):
    result = profile_dataset(validate(dataset))

    assert result.feature_to_sample_ratio == pytest.approx(
        2 / 6
    )


def test_constant_features(dataset):
    result = profile_dataset(validate(dataset))

    assert result.constant_features == ("constant",)


def test_no_constant_features(dataset):
    result = profile_dataset(
        validate(dataset.drop(columns=["constant"]))
    )

    assert result.constant_features == ()


def test_group_size_statistics(dataset):
    result = profile_dataset(validate(dataset))

    assert result.min_group_size == 1
    assert result.max_group_size == 3
    assert result.mean_group_size == 2
    assert result.median_group_size == 2


def test_singleton_groups(dataset):
    result = profile_dataset(validate(dataset))

    assert result.singleton_groups == 1


def test_unused_group_categories(dataset):
    dataset["group"] = pd.Categorical(
        dataset["group"],
        categories=["A", "B", "C", "unused"],
    )

    result = profile_dataset(validate(dataset))

    assert result.n_groups == 3
    assert result.min_group_size == 1


def test_no_duplicates(dataset):
    result = analyze_duplicates(validate(dataset))

    assert all(
        value == 0
        for value in result.to_dict().values()
    )


def test_repeated_observations(duplicates):
    result = analyze_duplicates(validate(duplicates))

    assert result.repeated_observation_rows == 2
    assert result.redundant_observation_rows == 1


def test_duplicate_features(duplicates):
    result = analyze_duplicates(validate(duplicates))

    assert result.duplicate_feature_rows == 5
    assert result.redundant_feature_rows == 3


def test_cross_group_duplicates(duplicates):
    result = analyze_duplicates(validate(duplicates))

    assert result.cross_group_patterns == 1
    assert result.cross_group_rows == 3


def test_conflicting_labels(duplicates):
    result = analyze_duplicates(validate(duplicates))

    assert result.conflicting_label_patterns == 1
    assert result.conflicting_label_rows == 2


def test_duplicate_with_cross_group_conflict():
    df = pd.DataFrame({
        "group": ["A", "B", "C"],
        "feature": [1, 1, 2],
        "label": [0, 1, 1],
    })

    result = analyze_duplicates(validate(df))

    assert result.cross_group_patterns == 1
    assert result.conflicting_label_patterns == 1
    assert result.cross_group_rows == 2
    assert result.conflicting_label_rows == 2


def test_duplicate_rows_preserved(duplicates):
    validated = validate(duplicates)

    analyze_duplicates(validated)

    assert validated.n_samples == 7


def test_class_counts(dataset):
    result = analyze_distribution(validate(dataset))

    counts = {
        item.label: item.samples
        for item in result.classes
    }

    assert counts == {"0": 3, "1": 3}


def test_class_proportions(dataset):
    result = analyze_distribution(validate(dataset))

    assert sum(
        item.proportion for item in result.classes
    ) == pytest.approx(1.0)


def test_balanced_classes(dataset):
    result = analyze_distribution(validate(dataset))

    assert result.imbalance_ratio == 1.0
    assert result.majority_baseline_accuracy == 0.5


def test_imbalanced_classes(dataset):
    dataset["label"] = [0, 0, 0, 0, 0, 1]

    result = analyze_distribution(validate(dataset))

    assert result.imbalance_ratio == 5.0
    assert result.majority_baseline_accuracy == pytest.approx(
        5 / 6
    )
    assert result.majority_baseline_balanced_accuracy == 0.5


def test_group_class_counts(dataset):
    result = analyze_distribution(validate(dataset))

    assert result.single_class_groups == 1
    assert result.mixed_class_groups == 2


def test_sufficient_group_coverage(dataset):
    result = analyze_distribution(validate(dataset))

    assert result.min_groups_per_class == 2
    assert result.necessary_group_coverage_met is True


def test_insufficient_group_coverage(dataset):
    dataset["label"] = [0, 0, 0, 0, 0, 1]

    result = analyze_distribution(validate(dataset))

    assert result.classes_in_single_group == ("1",)
    assert result.min_groups_per_class == 1
    assert result.necessary_group_coverage_met is False


def test_multiclass_baseline(dataset):
    dataset["label"] = [0, 1, 2, 0, 1, 2]

    result = analyze_distribution(validate(dataset))

    assert len(result.classes) == 3

    assert (
        result.majority_baseline_balanced_accuracy
        == pytest.approx(1 / 3)
    )


def test_string_labels(dataset):
    dataset["label"] = [
        "negative", "negative", "positive",
        "negative", "positive", "positive",
    ]

    result = analyze_distribution(validate(dataset))

    assert {
        item.label for item in result.classes
    } == {"negative", "positive"}


@pytest.mark.parametrize(
    "function",
    [
        profile_dataset,
        analyze_duplicates,
        analyze_distribution,
    ],
)
def test_invalid_input(function):
    with pytest.raises(TypeError):
        function(None)


@pytest.mark.parametrize(
    "function",
    [
        profile_dataset,
        analyze_duplicates,
        analyze_distribution,
    ],
)
def test_input_unchanged(dataset, function):
    validated = validate(dataset)

    original_X = validated.X.copy(deep=True)
    original_y = validated.y.copy(deep=True)
    original_groups = validated.groups.copy(deep=True)

    function(validated)

    pd.testing.assert_frame_equal(
        validated.X, original_X
    )

    pd.testing.assert_series_equal(
        validated.y, original_y
    )

    pd.testing.assert_series_equal(
        validated.groups, original_groups
    )


@pytest.mark.parametrize(
    "function",
    [
        profile_dataset,
        analyze_duplicates,
        analyze_distribution,
    ],
)
def test_json_serialization(dataset, function):
    result = function(validate(dataset))

    serialized = json.dumps(
        result.to_dict(),
        allow_nan=False,
    )

    assert isinstance(json.loads(serialized), dict)
