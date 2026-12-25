"""Controlled matched fixed-test partitions for grouped classification."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from numbers import Integral, Real
import math

import numpy as np

from modeltrust.validation import ValidatedDataset
from modeltrust.splitting import split_group_separated


class MatchedEvaluationError(ValueError):
    """Raised when a valid matched evaluation cannot be constructed."""


@dataclass(frozen=True)
class MatchedPartition:
    random_state: int
    n_samples: int

    requested_test_size: float
    requested_fixed_test_fraction: float
    actual_fixed_test_fraction: float

    initial_holdout_indices: tuple[int, ...]
    fixed_test_indices: tuple[int, ...]
    clean_train_indices: tuple[int, ...]
    overlap_train_indices: tuple[int, ...]

    eligible_replacement_indices: tuple[int, ...]
    removed_clean_indices: tuple[int, ...]
    introduced_overlap_indices: tuple[int, ...]

    unused_clean_indices: tuple[int, ...]
    unused_overlap_indices: tuple[int, ...]

    clean_overlap_groups: int
    overlap_overlap_groups: int
    fixed_test_groups: int

    @property
    def train_samples(self):
        return len(self.clean_train_indices)

    @property
    def test_samples(self):
        return len(self.fixed_test_indices)

    @property
    def replacement_count(self):
        return len(self.introduced_overlap_indices)

    def to_dict(self):
        result = asdict(self)
        result.update(
            train_samples=self.train_samples,
            test_samples=self.test_samples,
            replacement_count=self.replacement_count,
        )
        return result


def _require(condition, message):
    if not condition:
        raise MatchedEvaluationError(message)


def _select_fixed_test(holdout, labels, groups, fraction, rng):
    """Select fixed test rows while retaining replacement candidates."""

    grouped_rows = defaultdict(list)

    for index in holdout:
        grouped_rows[groups[index]].append(index)

    buckets = [
        rng.permutation(rows).tolist()
        for rows in grouped_rows.values()
    ]

    minimums = [1 for rows in buckets]
    maximums = [max(1, len(rows) - 1) for rows in buckets]
    ideals = [len(rows) * fraction for rows in buckets]

    counts = [
        min(high, max(low, math.floor(ideal)))
        for low, high, ideal in zip(
            minimums, maximums, ideals
        )
    ]

    target = round(len(holdout) * fraction)
    target = min(sum(maximums), max(sum(minimums), target))

    while sum(counts) < target:
        possible = [
            i for i in range(len(buckets))
            if counts[i] < maximums[i]
        ]

        chosen = max(
            possible,
            key=lambda i: ideals[i] - counts[i],
        )

        counts[chosen] += 1

    while sum(counts) > target:
        possible = [
            i for i in range(len(buckets))
            if counts[i] > minimums[i]
        ]

        chosen = max(
            possible,
            key=lambda i: counts[i] - ideals[i],
        )

        counts[chosen] -= 1

    fixed = {
        index
        for rows, count in zip(buckets, counts)
        for index in rows[:count]
    }

    candidates = set(holdout) - fixed
    coverage = Counter(labels[i] for i in fixed)

    all_classes = dict.fromkeys(labels[i] for i in holdout)

    # Repair missing class coverage without consulting model scores.
    for label in all_classes:
        if coverage[label]:
            continue

        incoming_options = [
            i for i in sorted(candidates)
            if labels[i] == label
        ]

        swapped = False

        for incoming in incoming_options:
            outgoing_options = [
                i for i in sorted(fixed)
                if groups[i] == groups[incoming]
                and coverage[labels[i]] > 1
            ]

            if not outgoing_options:
                continue

            outgoing = outgoing_options[0]

            fixed.remove(outgoing)
            fixed.add(incoming)

            candidates.remove(incoming)
            candidates.add(outgoing)

            coverage[labels[outgoing]] -= 1
            coverage[label] += 1

            swapped = True
            break

        if not swapped:
            _require(
                bool(incoming_options),
                "Unable to preserve fixed-test class coverage.",
            )

            incoming = incoming_options[0]

            candidates.remove(incoming)
            fixed.add(incoming)
            coverage[label] += 1

    return tuple(sorted(fixed)), tuple(sorted(candidates))


def _verify_partition(partition, labels, groups):
    p = partition

    universe = set(range(p.n_samples))
    clean = set(p.clean_train_indices)
    overlap = set(p.overlap_train_indices)
    fixed = set(p.fixed_test_indices)
    holdout = set(p.initial_holdout_indices)
    eligible = set(p.eligible_replacement_indices)
    removed = set(p.removed_clean_indices)
    introduced = set(p.introduced_overlap_indices)

    index_sequences = (
        p.clean_train_indices,
        p.overlap_train_indices,
        p.fixed_test_indices,
        p.initial_holdout_indices,
        p.eligible_replacement_indices,
        p.removed_clean_indices,
        p.introduced_overlap_indices,
        p.unused_clean_indices,
        p.unused_overlap_indices,
    )

    for sequence in index_sequences:
        _require(
            len(sequence) == len(set(sequence)),
            "Duplicate positional indices.",
        )
        _require(
            set(sequence) <= universe,
            "Index outside dataset boundaries.",
        )

    _require(
        bool(clean and overlap and fixed),
        "Empty training or fixed-test partition.",
    )

    _require(
        not (clean & holdout)
        and clean | holdout == universe,
        "Invalid initial group partition.",
    )

    _require(
        not (clean & fixed) and not (overlap & fixed),
        "Training and fixed-test rows overlap.",
    )

    _require(
        len(clean) == len(overlap),
        "Training sizes differ.",
    )

    clean_counts = Counter(labels[i] for i in clean)
    overlap_counts = Counter(labels[i] for i in overlap)

    _require(
        clean_counts == overlap_counts,
        "Training class counts differ.",
    )

    _require(
        set(clean_counts) == set(labels)
        and {labels[i] for i in fixed} == set(labels),
        "Target class coverage is incomplete.",
    )

    fixed_groups = {groups[i] for i in fixed}
    clean_groups = {groups[i] for i in clean}
    overlap_groups = {groups[i] for i in overlap}

    _require(
        not (clean_groups & fixed_groups),
        "Clean training contains fixed-test groups.",
    )

    _require(
        bool(overlap_groups & fixed_groups),
        "No controlled group exposure was achieved.",
    )

    _require(
        eligible == holdout - fixed,
        "Replacement candidates are inconsistent.",
    )

    _require(
        {groups[i] for i in eligible} <= fixed_groups,
        "Replacement candidate belongs to an unrelated group.",
    )

    _require(
        removed == clean - overlap
        and introduced == overlap - clean,
        "Replacement records are inconsistent.",
    )

    _require(
        bool(introduced)
        and introduced <= eligible
        and len(removed) == len(introduced),
        "Invalid class-matched replacements.",
    )

    for old, new in zip(
        p.removed_clean_indices,
        p.introduced_overlap_indices,
    ):
        _require(
            labels[old] == labels[new],
            "Replacement changes training class counts.",
        )

    _require(
        set(p.unused_clean_indices)
        == universe - clean - fixed,
        "Clean unused-row accounting is incorrect.",
    )

    _require(
        set(p.unused_overlap_indices)
        == universe - overlap - fixed,
        "Overlap unused-row accounting is incorrect.",
    )


def build_matched_partition(
    dataset,
    *,
    test_size=0.30,
    fixed_test_fraction=0.50,
    random_state=42,
    n_candidates=100,
):
    """Construct equal-size, class-matched training conditions."""

    _require(
        isinstance(dataset, ValidatedDataset),
        "Expected a ValidatedDataset.",
    )

    _require(
        dataset.objective == "unseen_groups",
        "Only unseen_groups is supported.",
    )

    _require(
        isinstance(fixed_test_fraction, Real)
        and not isinstance(fixed_test_fraction, (bool, np.bool_))
        and math.isfinite(fixed_test_fraction)
        and 0 < fixed_test_fraction < 1,
        "fixed_test_fraction must be finite and between zero and one.",
    )

    _require(
        isinstance(random_state, Integral)
        and not isinstance(random_state, (bool, np.bool_))
        and 0 <= random_state <= 2**32 - 1,
        "Invalid random seed.",
    )

    seed = int(random_state)
    rng = np.random.default_rng(seed)

    try:
        initial = split_group_separated(
            dataset,
            test_size=test_size,
            random_state=seed,
            n_candidates=n_candidates,
        )
    except (ValueError, TypeError) as exc:
        raise MatchedEvaluationError(
            f"Initial group separation failed for seed {seed}: {exc}"
        ) from exc

    labels = dataset.y.tolist()
    groups = dataset.groups.tolist()

    clean = tuple(int(i) for i in initial.train_indices)
    holdout = tuple(int(i) for i in initial.test_indices)

    fixed, eligible = _select_fixed_test(
        holdout,
        labels,
        groups,
        fixed_test_fraction,
        rng,
    )

    clean_by_class = defaultdict(list)
    eligible_by_class = defaultdict(list)

    for index in clean:
        clean_by_class[labels[index]].append(index)

    for index in eligible:
        eligible_by_class[labels[index]].append(index)

    removed = []
    introduced = []

    for label, candidates in eligible_by_class.items():
        available = clean_by_class[label]

        count = min(len(candidates), len(available))

        if count == 0:
            continue

        removed.extend(
            rng.choice(
                available,
                size=count,
                replace=False,
            ).tolist()
        )

        introduced.extend(
            rng.choice(
                candidates,
                size=count,
                replace=False,
            ).tolist()
        )

    _require(
        bool(introduced),
        f"Seed {seed}: no feasible class-matched replacements found.",
    )

    replacement_map = dict(zip(removed, introduced))

    overlap = tuple(
        replacement_map.get(index, index)
        for index in clean
    )

    universe = set(range(dataset.n_samples))
    fixed_groups = {groups[i] for i in fixed}

    result = MatchedPartition(
        random_state=seed,
        n_samples=dataset.n_samples,

        requested_test_size=float(test_size),
        requested_fixed_test_fraction=float(fixed_test_fraction),
        actual_fixed_test_fraction=len(fixed) / len(holdout),

        initial_holdout_indices=holdout,
        fixed_test_indices=fixed,
        clean_train_indices=clean,
        overlap_train_indices=overlap,

        eligible_replacement_indices=eligible,
        removed_clean_indices=tuple(removed),
        introduced_overlap_indices=tuple(introduced),

        unused_clean_indices=tuple(
            sorted(universe - set(clean) - set(fixed))
        ),
        unused_overlap_indices=tuple(
            sorted(universe - set(overlap) - set(fixed))
        ),

        clean_overlap_groups=len(
            {groups[i] for i in clean} & fixed_groups
        ),
        overlap_overlap_groups=len(
            {groups[i] for i in overlap} & fixed_groups
        ),
        fixed_test_groups=len(fixed_groups),
    )

    _verify_partition(result, labels, groups)

    return result
