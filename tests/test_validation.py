"""Tests for the ModelTrust dataset validation engine."""

import numpy as np
import pandas as pd
import pytest

from modeltrust.validation import (
    validate_dataset,
    DatasetValidationError,
)


@pytest.fixture
def dataset():
    return pd.DataFrame({
        "patient_id": ["P01", "P01", "P02", "P02"],
        "age": [45, 45, 52, 52],
        "heart_rate": [82, 85, 76, 79],
        "disease": [1, 1, 0, 0],
    })


def validate(data, **kwargs):
    options = {
        "target": "disease",
        "group": "patient_id",
        "objective": "unseen_groups",
    }
    options.update(kwargs)
    return validate_dataset(data, **options)


def test_valid_dataframe(dataset):
    result = validate(dataset)
    assert result.n_samples == 4
    assert result.n_features == 2
    assert result.n_classes == 2
    assert result.n_groups == 2


def test_feature_separation(dataset):
    result = validate(dataset)
    assert list(result.X.columns) == ["age", "heart_rate"]
    assert result.y.tolist() == [1, 1, 0, 0]
    assert result.groups.tolist() == [
        "P01", "P01", "P02", "P02"
    ]


def test_original_unchanged(dataset):
    original = dataset.copy(deep=True)
    validate(dataset)
    pd.testing.assert_frame_equal(dataset, original)


def test_valid_csv(dataset, tmp_path):
    path = tmp_path / "dataset.csv"
    dataset.to_csv(path, index=False)
    result = validate(path)
    assert result.n_samples == 4
    assert result.n_features == 2


def test_excluded_feature(dataset):
    result = validate(dataset, exclude=["age"])
    assert list(result.X.columns) == ["heart_rate"]


def test_empty_dataset(dataset):
    with pytest.raises(DatasetValidationError):
        validate(dataset.iloc[:0])


def test_missing_target(dataset):
    with pytest.raises(DatasetValidationError):
        validate(dataset.drop(columns=["disease"]))


def test_missing_group(dataset):
    with pytest.raises(DatasetValidationError):
        validate(dataset.drop(columns=["patient_id"]))


def test_same_target_and_group(dataset):
    with pytest.raises(DatasetValidationError):
        validate(dataset, group="disease")


def test_invalid_excluded_column(dataset):
    with pytest.raises(DatasetValidationError):
        validate(dataset, exclude=["unknown"])


def test_no_features(dataset):
    with pytest.raises(DatasetValidationError):
        validate(dataset[["patient_id", "disease"]])


def test_duplicate_columns(dataset):
    dataset.columns = [
        "patient_id", "age", "age", "disease"
    ]
    with pytest.raises(DatasetValidationError):
        validate(dataset)


def test_empty_column_name(dataset):
    dataset = dataset.rename(columns={"age": ""})
    with pytest.raises(DatasetValidationError):
        validate(dataset)


def test_categorical_feature(dataset):
    dataset["age"] = ["young", "young", "old", "old"]
    with pytest.raises(DatasetValidationError):
        validate(dataset)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_features(dataset, value):
    dataset["age"] = dataset["age"].astype(float)
    dataset.loc[0, "age"] = value
    with pytest.raises(DatasetValidationError):
        validate(dataset)


def test_missing_target_value(dataset):
    dataset["disease"] = [1, 1, np.nan, 0]
    with pytest.raises(DatasetValidationError):
        validate(dataset)


def test_missing_group_value(dataset):
    dataset.loc[0, "patient_id"] = None
    with pytest.raises(DatasetValidationError):
        validate(dataset)


def test_single_class(dataset):
    dataset["disease"] = 1
    with pytest.raises(DatasetValidationError):
        validate(dataset)


def test_single_group(dataset):
    dataset["patient_id"] = "P01"
    with pytest.raises(DatasetValidationError):
        validate(dataset)


def test_continuous_target(dataset):
    dataset["disease"] = [0.1, 0.2, 0.3, 0.4]
    with pytest.raises(DatasetValidationError):
        validate(dataset)


def test_multiclass_target(dataset):
    dataset["disease"] = [0, 1, 2, 2]
    assert validate(dataset).n_classes == 3


def test_string_target(dataset):
    dataset["disease"] = ["yes", "yes", "no", "no"]
    assert validate(dataset).n_classes == 2


def test_unsupported_objective(dataset):
    with pytest.raises(DatasetValidationError):
        validate(dataset, objective="future_prediction")


def test_missing_csv(tmp_path):
    with pytest.raises(DatasetValidationError):
        validate(tmp_path / "missing.csv")


def test_duplicate_csv_header(tmp_path):
    path = tmp_path / "duplicate.csv"

    path.write_text(
        "patient_id,age,age,disease\n"
        "P01,45,82,1\n"
        "P02,52,76,0\n",
        encoding="utf-8",
    )

    with pytest.raises(
        DatasetValidationError,
        match="CSV contains duplicate column names",
    ):
        validate(path)



def test_unsupported_input():
    with pytest.raises(DatasetValidationError):
        validate([1, 2, 3])


def test_duplicates_preserved(dataset):
    duplicated = pd.concat(
        [dataset, dataset.iloc[[0]]],
        ignore_index=True,
    )
    result = validate(duplicated)
    assert result.n_samples == 5


def test_returned_features_are_independent(dataset):
    original = dataset.copy(deep=True)
    result = validate(dataset)
    result.X.loc[0, "age"] = 999
    pd.testing.assert_frame_equal(dataset, original)
