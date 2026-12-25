"""Exact duplicate analysis for validated datasets."""

from dataclasses import dataclass, asdict

import pandas as pd

from modeltrust.validation import ValidatedDataset


@dataclass(frozen=True)
class DuplicateProfile:
    """Counts of exact duplicate patterns and observations."""

    repeated_observation_rows: int
    redundant_observation_rows: int
    duplicate_feature_rows: int
    redundant_feature_rows: int
    cross_group_patterns: int
    cross_group_rows: int
    conflicting_label_patterns: int
    conflicting_label_rows: int

    def to_dict(self) -> dict:
        return asdict(self)


def analyze_duplicates(
    dataset: ValidatedDataset,
) -> DuplicateProfile:
    """Identify exact duplicates without deleting observations."""

    if not isinstance(dataset, ValidatedDataset):
        raise TypeError("Expected a ValidatedDataset.")

    features = dataset.X.reset_index(drop=True).copy()
    features.columns = range(features.shape[1])

    feature_columns = list(features.columns)

    group_column = len(feature_columns)
    target_column = group_column + 1

    observations = features.copy()

    observations[group_column] = (
        dataset.groups.reset_index(drop=True)
    )

    observations[target_column] = (
        dataset.y.reset_index(drop=True)
    )

    repeated_mask = observations.duplicated(
        keep=False
    )

    redundant_observations = observations.duplicated(
        keep="first"
    )

    feature_mask = features.duplicated(
        keep=False
    )

    redundant_features = features.duplicated(
        keep="first"
    )

    duplicate_data = observations.loc[feature_mask]

    cross_group_patterns = 0
    cross_group_rows = 0
    conflicting_label_patterns = 0
    conflicting_label_rows = 0

    if not duplicate_data.empty:
        grouped = duplicate_data.groupby(
            feature_columns,
            sort=False,
            observed=True,
            dropna=False,
        )

        summary = grouped.agg(
            rows=(group_column, "size"),
            groups=(group_column, "nunique"),
            labels=(target_column, "nunique"),
        )

        cross_group = summary["groups"] > 1
        conflicting = summary["labels"] > 1

        cross_group_patterns = int(cross_group.sum())
        cross_group_rows = int(
            summary.loc[cross_group, "rows"].sum()
        )

        conflicting_label_patterns = int(
            conflicting.sum()
        )

        conflicting_label_rows = int(
            summary.loc[conflicting, "rows"].sum()
        )

    return DuplicateProfile(
        repeated_observation_rows=int(
            repeated_mask.sum()
        ),
        redundant_observation_rows=int(
            redundant_observations.sum()
        ),
        duplicate_feature_rows=int(
            feature_mask.sum()
        ),
        redundant_feature_rows=int(
            redundant_features.sum()
        ),
        cross_group_patterns=cross_group_patterns,
        cross_group_rows=cross_group_rows,
        conflicting_label_patterns=(
            conflicting_label_patterns
        ),
        conflicting_label_rows=conflicting_label_rows,
    )
