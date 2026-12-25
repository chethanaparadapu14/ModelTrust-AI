"""Regression tests for strict CSV parsing."""

import pandas as pd
import pytest

from modeltrust.validation import (
    validate_dataset,
    DatasetValidationError,
)


def load_csv(tmp_path, content):
    path = tmp_path / "dataset.csv"
    path.write_text(content, encoding="utf-8", newline="")

    return validate_dataset(
        path,
        target="label",
        group="group_id",
        objective="unseen_groups",
    )


def test_leading_zero_identifiers(tmp_path):
    result = load_csv(
        tmp_path,
        "group_id,feature,label\n"
        "001,10,0\n"
        "1,20,1\n",
    )

    assert result.groups.tolist() == ["001", "1"]
    assert result.n_groups == 2


def test_numeric_group_ids_are_text(tmp_path):
    result = load_csv(
        tmp_path,
        "group_id,feature,label\n"
        "100,10,0\n"
        "200,20,1\n",
    )

    assert result.groups.tolist() == ["100", "200"]


def test_literal_na_identifiers(tmp_path):
    result = load_csv(
        tmp_path,
        "group_id,feature,label\n"
        "NA,10,0\n"
        "NULL,20,1\n",
    )

    assert result.groups.tolist() == ["NA", "NULL"]


@pytest.mark.parametrize(
    "record",
    [
        "A,10,0,extra",
        "A,10",
        "A",
        "",
    ],
)
def test_invalid_record_width(tmp_path, record):
    content = (
        "group_id,feature,label\n"
        "B,20,1\n"
        + record + "\n"
    )

    with pytest.raises(
        DatasetValidationError,
        match="Malformed CSV record",
    ):
        load_csv(tmp_path, content)


def test_missing_group(tmp_path):
    with pytest.raises(
        DatasetValidationError,
        match="Group contains missing values",
    ):
        load_csv(
            tmp_path,
            "group_id,feature,label\n"
            ",10,0\n"
            "B,20,1\n",
        )


def test_blank_group(tmp_path):
    with pytest.raises(
        DatasetValidationError,
        match="Group contains blank values",
    ):
        load_csv(
            tmp_path,
            "group_id,feature,label\n"
            "   ,10,0\n"
            "B,20,1\n",
        )


def test_missing_feature(tmp_path):
    with pytest.raises(
        DatasetValidationError,
        match="Features contain missing values",
    ):
        load_csv(
            tmp_path,
            "group_id,feature,label\n"
            "A,,0\n"
            "B,20,1\n",
        )


def test_missing_target(tmp_path):
    with pytest.raises(
        DatasetValidationError,
        match="Target contains missing values",
    ):
        load_csv(
            tmp_path,
            "group_id,feature,label\n"
            "A,10,\n"
            "B,20,1\n",
        )


def test_malformed_quoting(tmp_path):
    with pytest.raises(
        DatasetValidationError,
        match="Unable to read CSV",
    ):
        load_csv(
            tmp_path,
            "group_id,feature,label\n"
            '"A,10,0\n'
            "B,20,1\n",
        )


def test_quoted_group_identifier(tmp_path):
    result = load_csv(
        tmp_path,
        "group_id,feature,label\n"
        '"patient,A",10,0\n'
        '"patient,B",20,1\n',
    )

    assert result.groups.tolist() == [
        "patient,A", "patient,B"
    ]


def test_quoted_multiline_identifier(tmp_path):
    result = load_csv(
        tmp_path,
        "group_id,feature,label\n"
        '"patient\nA",10,0\n'
        "B,20,1\n",
    )

    assert result.groups.tolist() == [
        "patient\nA", "B"
    ]


def test_utf8_bom(tmp_path):
    result = load_csv(
        tmp_path,
        "\ufeffgroup_id,feature,label\n"
        "A,10,0\n"
        "B,20,1\n",
    )

    assert result.n_samples == 2


def test_dataframe_numeric_groups_preserved():
    df = pd.DataFrame({
        "group_id": [100, 200],
        "feature": [10, 20],
        "label": [0, 1],
    })

    result = validate_dataset(
        df,
        target="label",
        group="group_id",
        objective="unseen_groups",
    )

    assert result.groups.tolist() == [100, 200]
