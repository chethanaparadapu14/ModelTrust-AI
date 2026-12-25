"""Input validation for grouped classification datasets."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from io import StringIO
import csv

import numpy as np
import pandas as pd
from sklearn.utils.multiclass import type_of_target


class DatasetValidationError(ValueError):
    """Raised when a dataset violates the input contract."""


@dataclass
class ValidatedDataset:
    """Validated inputs for downstream evaluation."""

    X: pd.DataFrame
    y: pd.Series
    groups: pd.Series
    target: str
    group: str
    objective: str
    excluded_columns: tuple[str, ...]

    @property
    def n_samples(self) -> int:
        return len(self.X)

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    @property
    def n_classes(self) -> int:
        return self.y.nunique()

    @property
    def n_groups(self) -> int:
        return self.groups.nunique()


def _load_dataset(data, *, group):
    """Load CSV data while preserving group identifiers."""

    if isinstance(data, pd.DataFrame):
        return data.copy(deep=True)

    if not isinstance(data, (str, Path)):
        raise DatasetValidationError(
            "Data must be a CSV path or pandas DataFrame."
        )

    path = Path(data)

    if path.suffix.lower() != ".csv":
        raise DatasetValidationError(
            "Only CSV files are supported."
        )

    if not path.is_file():
        raise DatasetValidationError(
            f"Dataset file not found: {path}"
        )

    try:
        with path.open(
            "r", encoding="utf-8-sig", newline=""
        ) as file:
            text = file.read()

        if "\x00" in text:
            raise DatasetValidationError(
                "CSV contains null characters."
            )

        reader = csv.reader(
            StringIO(text, newline=""),
            strict=True,
        )

        header = next(reader, [])

        if not header:
            raise DatasetValidationError(
                "CSV header is empty."
            )

        if len(header) != len(set(header)):
            raise DatasetValidationError(
                "CSV contains duplicate column names."
            )

        if any(not name.strip() for name in header):
            raise DatasetValidationError(
                "CSV contains empty column names."
            )

        if group not in header:
            raise DatasetValidationError(
                f"Required column not found: {group}"
            )

        expected_width = len(header)

        for record in reader:
            if len(record) != expected_width:
                raise DatasetValidationError(
                    f"Malformed CSV record ending at line "
                    f"{reader.line_num}: expected "
                    f"{expected_width} fields, found "
                    f"{len(record)}."
                )

        return pd.read_csv(
            StringIO(text),
            dtype={group: str},
            keep_default_na=False,
            na_values=[""],
            skip_blank_lines=False,
            on_bad_lines="error",
        )

    except DatasetValidationError:
        raise
    except (
        OSError, UnicodeError, ValueError, csv.Error
    ) as exc:
        raise DatasetValidationError(
            f"Unable to read CSV: {exc}"
        ) from exc


def _validate_identifiers(series, role):
    values = series.tolist()

    for value in values:
        if not isinstance(
            value,
            (str, int, float, bool,
             np.integer, np.floating, np.bool_)
        ):
            raise DatasetValidationError(
                f"{role} contains unsupported values."
            )

        if isinstance(value, str):
            if not value.strip():
                raise DatasetValidationError(
                    f"{role} contains blank values."
                )

        if isinstance(value, (float, np.floating)):
            if not np.isfinite(value):
                raise DatasetValidationError(
                    f"{role} contains non-finite values."
                )

    if any(isinstance(v, str) for v in values):
        if not all(isinstance(v, str) for v in values):
            raise DatasetValidationError(
                f"{role} mixes string and numerical values."
            )


def validate_dataset(
    data: pd.DataFrame | str | Path,
    *,
    target: str,
    group: str,
    objective: str,
    exclude: Sequence[str] | None = None,
) -> ValidatedDataset:
    """Validate data without modifying the original input."""

    if objective != "unseen_groups":
        raise DatasetValidationError(
            "Supported objective: unseen_groups."
        )

    if not isinstance(target, str) or not target.strip():
        raise DatasetValidationError(
            "Target must be a non-empty column name."
        )

    if not isinstance(group, str) or not group.strip():
        raise DatasetValidationError(
            "Group must be a non-empty column name."
        )

    if target == group:
        raise DatasetValidationError(
            "Target and group must be different columns."
        )

    df = _load_dataset(data, group=group)

    if df.empty:
        raise DatasetValidationError("Dataset is empty.")

    if not df.columns.is_unique:
        raise DatasetValidationError(
            "Column names must be unique."
        )

    if any(
        not isinstance(c, str) or not c.strip()
        for c in df.columns
    ):
        raise DatasetValidationError(
            "Column names must be non-empty strings."
        )

    for column in (target, group):
        if column not in df.columns:
            raise DatasetValidationError(
                f"Required column not found: {column}"
            )

    if exclude is None:
        excluded = ()
    else:
        if isinstance(exclude, str) or not isinstance(
            exclude, Sequence
        ):
            raise DatasetValidationError(
                "Exclude must be a sequence of column names."
            )

        if any(not isinstance(c, str) for c in exclude):
            raise DatasetValidationError(
                "Excluded column names must be strings."
            )

        excluded = tuple(dict.fromkeys(exclude))

    for column in excluded:
        if column not in df.columns:
            raise DatasetValidationError(
                f"Excluded column not found: {column}"
            )

    y = df[target].copy()
    groups = df[group].copy()

    if y.isna().any():
        raise DatasetValidationError(
            "Target contains missing values."
        )

    if groups.isna().any():
        raise DatasetValidationError(
            "Group contains missing values."
        )

    _validate_identifiers(y, "Target")
    _validate_identifiers(groups, "Group")

    if y.nunique() < 2:
        raise DatasetValidationError(
            "Classification requires at least two classes."
        )

    try:
        target_type = type_of_target(y)
    except (TypeError, ValueError) as exc:
        raise DatasetValidationError(
            "Invalid classification target."
        ) from exc

    if target_type not in ("binary", "multiclass"):
        raise DatasetValidationError(
            "Target must contain discrete class labels."
        )

    if groups.nunique() < 2:
        raise DatasetValidationError(
            "At least two distinct groups are required."
        )

    removed = tuple(
        dict.fromkeys((target, group, *excluded))
    )

    X = df.drop(columns=list(removed)).copy()

    if X.shape[1] == 0:
        raise DatasetValidationError(
            "No feature columns remain."
        )

    invalid_features = [
        column for column in X.columns
        if (
            not pd.api.types.is_numeric_dtype(X[column])
            or pd.api.types.is_complex_dtype(X[column])
        )
    ]

    if invalid_features:
        raise DatasetValidationError(
            f"Unsupported feature columns: {invalid_features}"
        )

    if X.isna().any().any():
        raise DatasetValidationError(
            "Features contain missing values."
        )

    if not np.isfinite(
        X.to_numpy(dtype=np.float64)
    ).all():
        raise DatasetValidationError(
            "Features contain non-finite values."
        )

    return ValidatedDataset(
        X=X.reset_index(drop=True),
        y=y.reset_index(drop=True),
        groups=groups.reset_index(drop=True),
        target=target,
        group=group,
        objective=objective,
        excluded_columns=removed,
    )
