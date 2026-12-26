import pytest

from dashboard.backend.csv_input import (
    inspect_csv,
    CSVInputError,
    MAX_CSV_BYTES,
)


def test_valid_csv():
    content = b"feature,target,group\n1,0,A\n2,1,B\n"

    result = inspect_csv(content)

    assert result.columns == ["feature", "target", "group"]
    assert result.rows == 2
    assert result.column_count == 3


def test_utf8_bom():
    content = b"\xef\xbb\xbff,target,group\n1,0,A\n"

    assert inspect_csv(content).columns[0] == "f"


def test_multiline_identifier():
    content = b'f,target,group\r\n1,0,"patient\nA"\r\n'

    assert inspect_csv(content).rows == 1


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"f,target,group\n",
        b"f,f,group\n1,0,A\n",
        b"f,,group\n1,0,A\n",
        b"f,target,group\n1,0\n",
        b"f,target,group\n1,0,A,B\n",
        b"f,target,group\n\x00,0,A\n",
        b"f,target,group\n\xff,0,A\n",
        b'f,target,group\n1,0,"A\n',
        b"target,group\n0,A\n",
        b"f,target,group\n\n",
    ],
)
def test_invalid_csv(content):
    with pytest.raises(CSVInputError):
        inspect_csv(content)


def test_file_size_limit():
    with pytest.raises(CSVInputError, match="10 MiB"):
        inspect_csv(b"x" * (MAX_CSV_BYTES + 1))


def test_row_limit():
    content = b"f,target,group\n" + b"1,0,A\n" * 5001

    with pytest.raises(CSVInputError, match="5000"):
        inspect_csv(content)


def test_exact_row_limit():
    content = b"f,target,group\n" + b"1,0,A\n" * 5000

    assert inspect_csv(content).rows == 5000


def test_column_limit():
    header = ",".join(f"c{i}" for i in range(103))
    row = ",".join(["1"] * 103)

    with pytest.raises(CSVInputError, match="102"):
        inspect_csv(f"{header}\n{row}\n".encode())
