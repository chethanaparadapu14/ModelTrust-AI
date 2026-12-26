"""Bounded CSV inspection for the ModelTrust dashboard."""

import csv
import io
from dataclasses import dataclass


MAX_CSV_BYTES = 10 * 1024 * 1024
MAX_ROWS = 5000
MAX_FEATURES = 100
MAX_COLUMNS = MAX_FEATURES + 2


class CSVInputError(ValueError):
    """Invalid dashboard CSV input."""


@dataclass(frozen=True)
class CSVSummary:
    columns: list[str]
    rows: int
    column_count: int


def inspect_csv(content: bytes) -> CSVSummary:
    if not content:
        raise CSVInputError("The CSV file is empty.")

    if len(content) > MAX_CSV_BYTES:
        raise CSVInputError("CSV exceeds the 10 MiB limit.")

    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CSVInputError(
            "CSV must use UTF-8 encoding."
        ) from exc

    if "\x00" in text:
        raise CSVInputError("CSV contains null characters.")

    reader = csv.reader(
        io.StringIO(text, newline=""),
        strict=True,
    )

    try:
        columns = next(reader, None)

        if not columns:
            raise CSVInputError("CSV header is missing.")

        if any(not name.strip() for name in columns):
            raise CSVInputError("CSV has an empty column name.")

        if len(set(columns)) != len(columns):
            raise CSVInputError("CSV has duplicate column names.")

        if not 3 <= len(columns) <= MAX_COLUMNS:
            raise CSVInputError(
                "CSV must contain 3 to 102 columns."
            )

        rows = 0

        for row in reader:
            if len(row) != len(columns):
                raise CSVInputError(
                    "CSV contains an inconsistent row width."
                )

            rows += 1

            if rows > MAX_ROWS:
                raise CSVInputError(
                    "CSV exceeds the 5000-observation limit."
                )

    except csv.Error as exc:
        raise CSVInputError(
            "CSV contains malformed records."
        ) from exc

    if rows == 0:
        raise CSVInputError("CSV contains no observations.")

    return CSVSummary(
        columns=columns,
        rows=rows,
        column_count=len(columns),
    )
