"""Reproducible splitting for grouped classification."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    GroupShuffleSplit,
)

from modeltrust.validation import ValidatedDataset


class SplitError(ValueError):
    """Raised when a valid split cannot be produced."""


@dataclass(frozen=True)
class SplitResult:
    """Verified positional indices and split diagnostics."""

    strategy: str
    random_state: int
    requested_test_size: float
    actual_test_size: float

    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]

    train_samples: int
    test_samples: int

    train_groups: int
    test_groups: int
    overlapping_groups: int
    test_group_overlap_fraction: float

    train_class_counts: dict
    test_class_counts: dict


def _validate_configuration(
    dataset,
    test_size,
    random_state,
):
    if not isinstance(dataset, ValidatedDataset):
        raise SplitError(
            "Expected a ValidatedDataset."
        )

    if (
        isinstance(test_size, (bool, np.bool_))
        or not isinstance(test_size, Real)
        or not np.isfinite(test_size)
        or not 0 < test_size < 1
    ):
        raise SplitError(
            "test_size must be between zero and one."
        )

    if (
        isinstance(random_state, (bool, np.bool_))
        or not isinstance(random_state, Integral)
        or not 0 <= random_state <= 2**32 - 1
    ):
        raise SplitError(
            "random_state must be an integer "
            "between 0 and 2**32 - 1."
        )

    n = dataset.n_samples

    if not (
        n == len(dataset.y) == len(dataset.groups)
    ):
        raise SplitError(
            "Dataset components have inconsistent lengths."
        )


def _class_counts(labels):
    return {
        label: int(count)
        for label, count in
        labels.value_counts(sort=False).items()
        if count > 0
    }


def _build_split_result(
    dataset,
    train_indices,
    test_indices,
    *,
    strategy,
    test_size,
    random_state,
):
    train = np.asarray(train_indices)
    test = np.asarray(test_indices)

    n = dataset.n_samples

    if train.ndim != 1 or test.ndim != 1:
        raise SplitError(
            "Split indices must be one-dimensional."
        )

    if train.size == 0 or test.size == 0:
        raise SplitError(
            "Training and testing must be non-empty."
        )

    if (
        not np.issubdtype(train.dtype, np.integer)
        or not np.issubdtype(test.dtype, np.integer)
    ):
        raise SplitError(
            "Split indices must be integers."
        )

    combined = np.concatenate((train, test))

    if np.any(combined < 0) or np.any(combined >= n):
        raise SplitError(
            "Split indices are out of bounds."
        )

    if len(np.unique(train)) != len(train):
        raise SplitError(
            "Duplicate training indices."
        )

    if len(np.unique(test)) != len(test):
        raise SplitError(
            "Duplicate testing indices."
        )

    if np.intersect1d(train, test).size:
        raise SplitError(
            "Training and testing rows overlap."
        )

    if len(combined) != n:
        raise SplitError(
            "Split does not cover every observation."
        )

    all_classes = set(dataset.y.tolist())

    train_labels = dataset.y.iloc[train]
    test_labels = dataset.y.iloc[test]

    if set(train_labels.tolist()) != all_classes:
        raise SplitError(
            "Training partition lacks target classes."
        )

    if set(test_labels.tolist()) != all_classes:
        raise SplitError(
            "Testing partition lacks target classes."
        )

    train_groups = set(
        dataset.groups.iloc[train].tolist()
    )

    test_groups = set(
        dataset.groups.iloc[test].tolist()
    )

    overlap = train_groups & test_groups

    if strategy == "group_separated" and overlap:
        raise SplitError(
            "Group-separated split contains group overlap."
        )

    return SplitResult(
        strategy=strategy,
        random_state=int(random_state),
        requested_test_size=float(test_size),
        actual_test_size=len(test) / n,
        train_indices=tuple(map(int, train)),
        test_indices=tuple(map(int, test)),
        train_samples=len(train),
        test_samples=len(test),
        train_groups=len(train_groups),
        test_groups=len(test_groups),
        overlapping_groups=len(overlap),
        test_group_overlap_fraction=(
            len(overlap) / len(test_groups)
        ),
        train_class_counts=_class_counts(train_labels),
        test_class_counts=_class_counts(test_labels),
    )


def split_random_row(
    dataset: ValidatedDataset,
    *,
    test_size: float = 0.30,
    random_state: int = 42,
) -> SplitResult:
    """Produce a verified stratified random-row split."""

    _validate_configuration(
        dataset,
        test_size,
        random_state,
    )

    indices = np.arange(dataset.n_samples)

    try:
        train, test = train_test_split(
            indices,
            test_size=float(test_size),
            random_state=int(random_state),
            shuffle=True,
            stratify=dataset.y,
        )
    except ValueError as exc:
        raise SplitError(
            f"Unable to create stratified split: {exc}"
        ) from exc

    return _build_split_result(
        dataset,
        train,
        test,
        strategy="stratified_random_row",
        test_size=test_size,
        random_state=random_state,
    )


def split_group_separated(
    dataset: ValidatedDataset,
    *,
    test_size: float = 0.30,
    random_state: int = 42,
    n_candidates: int = 100,
) -> SplitResult:
    """Find a valid, reproducible group-separated partition."""

    _validate_configuration(
        dataset,
        test_size,
        random_state,
    )

    if (
        isinstance(n_candidates, (bool, np.bool_))
        or not isinstance(n_candidates, Integral)
        or not 1 <= n_candidates <= 10000
    ):
        raise SplitError(
            "n_candidates must be an integer "
            "between 1 and 10000."
        )

    test_size = float(test_size)
    random_state = int(random_state)
    n_candidates = int(n_candidates)

    group_codes, group_values = pd.factorize(
        dataset.groups,
        sort=False,
    )

    label_codes, label_values = pd.factorize(
        dataset.y,
        sort=False,
    )

    n_groups = len(group_values)
    n_classes = len(label_values)
    n_samples = dataset.n_samples

    group_class_counts = np.zeros(
        (n_groups, n_classes),
        dtype=np.int64,
    )

    np.add.at(
        group_class_counts,
        (group_codes, label_codes),
        1,
    )

    groups_per_class = (
        group_class_counts > 0
    ).sum(axis=0)

    if np.any(groups_per_class < 2):
        restricted = [
            str(label_values[i])
            for i in range(n_classes)
            if groups_per_class[i] < 2
        ]

        raise SplitError(
            "Group-separated class coverage is "
            "impossible because these classes "
            f"occur in fewer than two groups: "
            f"{restricted}"
        )

    total_counts = group_class_counts.sum(axis=0)

    overall_proportions = (
        total_counts / n_samples
    )

    pure_groups = bool(
        np.all(
            (group_class_counts > 0).sum(axis=1)
            == 1
        )
    )

    group_ids = np.arange(n_groups)

    best_score = None
    best_test_groups = None

    def consider(candidate):
        nonlocal best_score
        nonlocal best_test_groups

        candidate = np.asarray(
            candidate,
            dtype=np.int64,
        )

        if (
            candidate.size == 0
            or candidate.size == n_groups
        ):
            return

        test_counts = group_class_counts[
            candidate
        ].sum(axis=0)

        train_counts = total_counts - test_counts

        if (
            np.any(test_counts == 0)
            or np.any(train_counts == 0)
        ):
            return

        test_n = int(test_counts.sum())
        train_n = n_samples - test_n

        actual_fraction = test_n / n_samples

        size_error = abs(
            actual_fraction - test_size
        )

        test_distribution_error = (
            np.abs(
                test_counts / test_n
                - overall_proportions
            ).sum() / 2
        )

        train_distribution_error = (
            np.abs(
                train_counts / train_n
                - overall_proportions
            ).sum() / 2
        )

        distribution_error = (
            test_distribution_error
            + train_distribution_error
        ) / 2

        score = (
            size_error + distribution_error,
            size_error,
            distribution_error,
        )

        if best_score is None or score < best_score:
            best_score = score
            best_test_groups = candidate.copy()

    # Candidate strategy 1:
    # Stratified sampling of single-class groups.

    if pure_groups:
        group_labels = group_class_counts.argmax(
            axis=1
        )

        rng = np.random.RandomState(random_state)

        seeds = [random_state]

        seeds.extend(
            int(seed)
            for seed in rng.randint(
                0,
                2**32,
                size=n_candidates - 1,
                dtype=np.uint32,
            )
        )

        for seed in seeds:
            try:
                _, candidate = train_test_split(
                    group_ids,
                    test_size=test_size,
                    random_state=seed,
                    stratify=group_labels,
                )
            except ValueError:
                break

            consider(candidate)

    # Candidate strategy 2:
    # Group-aware random partitions.

    desired_groups = int(
        np.ceil(n_groups * test_size)
    )

    desired_groups = min(
        max(desired_groups, 1),
        n_groups - 1,
    )

    candidate_sizes = sorted({
        size
        for size in (
            desired_groups - 1,
            desired_groups,
            desired_groups + 1,
        )
        if 1 <= size < n_groups
    })

    for group_count in candidate_sizes:
        splitter = GroupShuffleSplit(
            n_splits=n_candidates,
            test_size=group_count,
            random_state=random_state,
        )

        for _, candidate in splitter.split(
            group_ids,
            groups=group_ids,
        ):
            consider(candidate)

    if best_test_groups is None:
        raise SplitError(
            "No valid group-separated partition "
            "was found within the candidate search. "
            "Try another test_size, random_state, "
            "or a larger n_candidates value. "
            "Search failure does not prove "
            "mathematical infeasibility."
        )

    test_mask = np.isin(
        group_codes,
        best_test_groups,
    )

    train = np.flatnonzero(~test_mask)
    test = np.flatnonzero(test_mask)

    return _build_split_result(
        dataset,
        train,
        test,
        strategy="group_separated",
        test_size=test_size,
        random_state=random_state,
    )
