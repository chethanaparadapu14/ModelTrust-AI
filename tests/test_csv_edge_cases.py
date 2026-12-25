"""Additional CSV integrity regression tests."""

import pytest

from modeltrust.validation import (
    validate_dataset,
    DatasetValidationError,
)


def load_bytes(tmp_path, content):
    path = tmp_path / "dataset.csv"
    path.write_bytes(content)

    return validate_dataset(
        path,
        target="label",
        group="group_id",
        objective="unseen_groups",
    )


@pytest.mark.parametrize(
    "content",
    [
        b"group_id,feature,label\nA\x00B,10,0\nC,20,1\n",
        b"group_id,feature,label\nA,1\x000,0\nB,20,1\n",
        b"group_id,feature,label\nA,10,0\x00\nB,20,1\n",
        b"group_id,fea\x00ture,label\nA,10,0\nB,20,1\n",
    ],
)
def test_null_characters_rejected(tmp_path, content):
    with pytest.raises(
        DatasetValidationError,
        match="CSV contains null characters",
    ):
        load_bytes(tmp_path, content)


def test_crlf_csv(tmp_path):
    result = load_bytes(
        tmp_path,
        b"group_id,feature,label\r\n"
        b"A,10,0\r\n"
        b"B,20,1\r\n",
    )

    assert result.groups.tolist() == ["A", "B"]
    assert result.n_samples == 2


def test_distinct_multiline_identifiers(tmp_path):
    result = load_bytes(
        tmp_path,
        b"group_id,feature,label\r\n"
        b'"patient\r\nA",10,0\r\n'
        b'"patient\nA",20,1\r\n',
    )

    assert result.groups.tolist() == [
        "patient\r\nA",
        "patient\nA",
    ]

    assert result.n_groups == 2


def test_duplicate_header_specific_error(tmp_path):
    with pytest.raises(
        DatasetValidationError,
        match="CSV contains duplicate column names",
    ):
        load_bytes(
            tmp_path,
            b"group_id,feature,feature,label\n"
            b"A,10,20,0\n"
            b"B,30,40,1\n",
        )
