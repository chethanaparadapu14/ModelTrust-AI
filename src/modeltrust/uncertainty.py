"""Conditional paired group bootstrap for matched evaluation."""

from dataclasses import asdict, dataclass
from numbers import Integral, Real
import math

import numpy as np

from modeltrust.matched_experiments import (
    MatchedComparison,
    MatchedExperimentResult,
)


DEFAULT_REPETITIONS = 2000
DEFAULT_CONFIDENCE = 0.95
DEFAULT_BOOTSTRAP_SEED = 42

MIN_TEST_GROUPS = 20
MIN_GROUPS_PER_CLASS = 10
MIN_VALID_FRACTION = 0.95
SIGN_TOLERANCE = 1e-12

METHOD = "paired_group_percentile_bootstrap"


class UncertaintyError(ValueError):
    """Raised for invalid uncertainty inputs."""


@dataclass(frozen=True)
class BootstrapConfig:
    n_bootstrap: int
    confidence_level: float
    bootstrap_seed: int


@dataclass(frozen=True)
class MetricUncertainty:
    model_name: str
    random_state: int
    metric_name: str

    observed_clean: float
    observed_overlap: float
    observed_gap_pp: float

    bootstrap_mean_gap_pp: float | None
    bootstrap_sd_pp: float | None

    ci_lower_pp: float | None
    ci_upper_pp: float | None

    confidence_level: float
    requested_repetitions: int
    valid_repetitions: int
    invalid_repetitions: int

    test_samples: int
    test_groups: int
    min_group_size: int
    max_group_size: int
    class_group_support: tuple
    min_groups_per_class: int

    interpretation: str
    warnings: tuple[str, ...]

    bootstrap_seed: int
    method: str = METHOD

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class UncertaintyResult:
    config: BootstrapConfig
    estimates: tuple[MetricUncertainty, ...]
    n_comparisons: int
    n_metric_estimates: int
    additional_model_fits: int = 0
    additional_predictions: int = 0

    def to_dict(self):
        return asdict(self)


def _require(condition, message):
    if not condition:
        raise UncertaintyError(message)


def _valid_seed(value):
    return (
        isinstance(value, Integral)
        and not isinstance(value, (bool, np.bool_))
        and 0 <= value <= 2**32 - 1
    )


def _normalize_config(
    n_bootstrap,
    confidence_level,
    bootstrap_seed,
):
    _require(
        isinstance(n_bootstrap, Integral)
        and not isinstance(n_bootstrap, (bool, np.bool_))
        and 200 <= n_bootstrap <= 20000,
        "n_bootstrap must be an integer from 200 to 20000.",
    )

    _require(
        isinstance(confidence_level, Real)
        and not isinstance(confidence_level, (bool, np.bool_))
        and math.isfinite(confidence_level)
        and 0 < confidence_level < 1,
        "confidence_level must be finite and between zero and one.",
    )

    _require(
        _valid_seed(bootstrap_seed),
        "Invalid bootstrap seed.",
    )

    return BootstrapConfig(
        n_bootstrap=int(n_bootstrap),
        confidence_level=float(confidence_level),
        bootstrap_seed=int(bootstrap_seed),
    )


def _scalar(value, name):
    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, str):
        _require(
            bool(value.strip()),
            f"{name} contains an empty value.",
        )

    elif isinstance(value, float):
        _require(
            math.isfinite(value),
            f"{name} contains a non-finite value.",
        )

    elif not isinstance(value, (int, bool)):
        raise UncertaintyError(
            f"{name} contains an unsupported value."
        )

    return value


def _sequence(values, name):
    return tuple(
        _scalar(value, name)
        for value in values
    )


def _validate_indices(indices):
    values = tuple(indices)

    for index in values:
        _require(
            isinstance(index, Integral)
            and not isinstance(index, (bool, np.bool_))
            and index >= 0,
            "Invalid fixed-test index.",
        )

    _require(
        len(values) == len(set(values)),
        "Duplicate fixed-test indices.",
    )

    return tuple(int(index) for index in values)


def _aggregate_pair(pair):
    """Convert paired predictions into group-class aggregates."""

    _require(
        isinstance(pair, MatchedComparison),
        "Expected a MatchedComparison.",
    )

    _require(
        _valid_seed(pair.random_state),
        "Invalid experiment random seed.",
    )

    clean = pair.clean
    overlap = pair.overlap

    _require(
        clean.condition == "clean"
        and overlap.condition == "overlap",
        "Invalid matched condition identifiers.",
    )

    clean_indices = _validate_indices(
        clean.source_test_indices
    )

    overlap_indices = _validate_indices(
        overlap.source_test_indices
    )

    _require(
        clean_indices == overlap_indices,
        "Fixed-test indices differ.",
    )

    y = _sequence(clean.y_true, "Actual labels")

    other_y = _sequence(
        overlap.y_true, "Overlap actual labels"
    )

    groups = _sequence(
        clean.test_groups, "Test groups"
    )

    other_groups = _sequence(
        overlap.test_groups, "Overlap test groups"
    )

    clean_pred = _sequence(
        clean.y_pred, "Clean predictions"
    )

    overlap_pred = _sequence(
        overlap.y_pred, "Overlap predictions"
    )

    _require(
        y == other_y,
        "Actual labels differ between conditions.",
    )

    _require(
        groups == other_groups,
        "Group identifiers differ between conditions.",
    )

    n = len(y)

    _require(
        n > 0
        and n == len(clean_indices)
        and n == len(groups)
        and n == len(clean_pred)
        and n == len(overlap_pred),
        "Inconsistent matched prediction lengths.",
    )

    labels = tuple(dict.fromkeys(y))
    unique_groups = tuple(dict.fromkeys(groups))

    _require(
        len(labels) >= 2,
        "At least two actual classes are required.",
    )

    _require(
        len(unique_groups) >= 2,
        "At least two distinct test groups are required.",
    )

    _require(
        set(clean_pred) <= set(labels)
        and set(overlap_pred) <= set(labels),
        "Predictions contain unknown classes.",
    )

    label_map = {
        label: index
        for index, label in enumerate(labels)
    }

    group_map = {
        group: index
        for index, group in enumerate(unique_groups)
    }

    group_codes = np.array(
        [group_map[group] for group in groups],
        dtype=np.int64,
    )

    class_codes = np.array(
        [label_map[label] for label in y],
        dtype=np.int64,
    )

    shape = (len(unique_groups), len(labels))

    counts = np.zeros(shape, dtype=np.int64)
    clean_correct = np.zeros(shape, dtype=np.int64)
    overlap_correct = np.zeros(shape, dtype=np.int64)

    clean_hits = np.array(
        [a == b for a, b in zip(y, clean_pred)],
        dtype=np.int64,
    )

    overlap_hits = np.array(
        [a == b for a, b in zip(y, overlap_pred)],
        dtype=np.int64,
    )

    np.add.at(
        counts,
        (group_codes, class_codes),
        1,
    )

    np.add.at(
        clean_correct,
        (group_codes, class_codes),
        clean_hits,
    )

    np.add.at(
        overlap_correct,
        (group_codes, class_codes),
        overlap_hits,
    )

    class_totals = counts.sum(axis=0)

    clean_totals = clean_correct.sum(axis=0)
    overlap_totals = overlap_correct.sum(axis=0)

    observed = {
        "accuracy": (
            clean_totals.sum() / n,
            overlap_totals.sum() / n,
        ),
        "balanced_accuracy": (
            np.mean(clean_totals / class_totals),
            np.mean(overlap_totals / class_totals),
        ),
    }

    for metric, (a, b) in observed.items():
        _require(
            math.isclose(
                float(a),
                float(getattr(clean, metric)),
                rel_tol=0,
                abs_tol=1e-10,
            )
            and math.isclose(
                float(b),
                float(getattr(overlap, metric)),
                rel_tol=0,
                abs_tol=1e-10,
            ),
            f"Stored {metric} does not match predictions.",
        )

        stored_gap = getattr(pair, metric + "_gap_pp")

        _require(
            math.isclose(
                (float(b) - float(a)) * 100,
                float(stored_gap),
                rel_tol=0,
                abs_tol=1e-8,
            ),
            f"Stored {metric} gap is inconsistent.",
        )

    return (
        counts,
        clean_correct,
        overlap_correct,
        labels,
        observed,
    )


def _bootstrap_gaps(
    counts,
    clean_correct,
    overlap_correct,
    config,
    random_state,
):
    """Generate group multiplicities and paired metric gaps."""

    n_groups = counts.shape[0]

    rng = np.random.default_rng(
        np.random.SeedSequence([
            config.bootstrap_seed,
            int(random_state),
        ])
    )

    probabilities = np.full(
        n_groups,
        1.0 / n_groups,
    )

    delta = overlap_correct - clean_correct

    accuracy_parts = []
    ba_parts = []

    # Batch processing bounds memory usage.
    batch_size = 64

    for start in range(
        0,
        config.n_bootstrap,
        batch_size,
    ):
        size = min(
            batch_size,
            config.n_bootstrap - start,
        )

        weights = rng.multinomial(
            n_groups,
            probabilities,
            size=size,
        )

        class_counts = weights @ counts
        class_delta = weights @ delta

        accuracy_gaps = (
            100.0
            * class_delta.sum(axis=1)
            / class_counts.sum(axis=1)
        )

        accuracy_parts.append(accuracy_gaps)

        valid = np.all(
            class_counts > 0,
            axis=1,
        )

        if np.any(valid):
            ba_gaps = 100.0 * np.mean(
                class_delta[valid]
                / class_counts[valid],
                axis=1,
            )

            ba_parts.append(ba_gaps)

    return {
        "accuracy": np.concatenate(accuracy_parts),
        "balanced_accuracy": (
            np.concatenate(ba_parts)
            if ba_parts
            else np.array([], dtype=float)
        ),
    }


def _make_estimate(
    pair,
    metric,
    gaps,
    observed,
    counts,
    labels,
    config,
):
    n_groups = counts.shape[0]
    n_samples = int(counts.sum())

    group_sizes = counts.sum(axis=1)

    class_support = np.count_nonzero(
        counts,
        axis=0,
    )

    min_support = int(class_support.min())

    warnings = []

    limited_support = (
        n_groups < MIN_TEST_GROUPS
        or min_support < MIN_GROUPS_PER_CLASS
    )

    if n_groups < MIN_TEST_GROUPS:
        warnings.append("limited_test_group_support")

    if min_support < MIN_GROUPS_PER_CLASS:
        warnings.append("limited_class_group_support")

    if config.n_bootstrap < 1000:
        warnings.append("low_bootstrap_repetitions")

    valid = len(gaps)

    invalid = config.n_bootstrap - valid

    if invalid:
        warnings.append("missing_class_repetitions")

    sufficient = (
        valid >= MIN_VALID_FRACTION
        * config.n_bootstrap
    )

    mean_gap = None
    sd_gap = None

    lower = None
    upper = None

    degenerate = False

    if valid:
        mean_gap = float(np.mean(gaps))
        sd_gap = float(np.std(gaps, ddof=0))

        degenerate = (
            float(np.ptp(gaps)) <= SIGN_TOLERANCE
        )

    if degenerate:
        warnings.append("degenerate_bootstrap_distribution")

    if sufficient:
        alpha = 1.0 - config.confidence_level

        lower, upper = (
            float(value)
            for value in np.quantile(
                gaps,
                [alpha / 2, 1 - alpha / 2],
            )
        )

    else:
        warnings.append(
            "insufficient_valid_repetitions"
        )

    if not sufficient:
        interpretation = "inconclusive_insufficient_repetitions"

    elif limited_support:
        interpretation = "inconclusive_limited_support"

    elif config.n_bootstrap < 1000:
        interpretation = "inconclusive_exploratory_only"

    elif degenerate:
        interpretation = "inconclusive_degenerate_distribution"

    elif lower > SIGN_TOLERANCE:
        interpretation = "positive_conditional_gap"

    elif upper < -SIGN_TOLERANCE:
        interpretation = "negative_conditional_gap"

    else:
        interpretation = "inconclusive_interval_includes_zero"

    clean_score, overlap_score = observed

    return MetricUncertainty(
        model_name=pair.model_name,
        random_state=int(pair.random_state),
        metric_name=metric,

        observed_clean=float(clean_score),
        observed_overlap=float(overlap_score),
        observed_gap_pp=(
            float(overlap_score) - float(clean_score)
        ) * 100,

        bootstrap_mean_gap_pp=mean_gap,
        bootstrap_sd_pp=sd_gap,

        ci_lower_pp=lower,
        ci_upper_pp=upper,

        confidence_level=config.confidence_level,
        requested_repetitions=config.n_bootstrap,
        valid_repetitions=valid,
        invalid_repetitions=invalid,

        test_samples=n_samples,
        test_groups=n_groups,
        min_group_size=int(group_sizes.min()),
        max_group_size=int(group_sizes.max()),

        class_group_support=tuple(
            (label, int(support))
            for label, support in zip(
                labels,
                class_support,
            )
        ),

        min_groups_per_class=min_support,

        interpretation=interpretation,
        warnings=tuple(warnings),

        bootstrap_seed=config.bootstrap_seed,
    )


def bootstrap_comparison(
    comparison,
    *,
    n_bootstrap=DEFAULT_REPETITIONS,
    confidence_level=DEFAULT_CONFIDENCE,
    bootstrap_seed=DEFAULT_BOOTSTRAP_SEED,
):
    """Estimate conditional gaps for one matched comparison."""

    config = _normalize_config(
        n_bootstrap,
        confidence_level,
        bootstrap_seed,
    )

    (
        counts,
        clean_correct,
        overlap_correct,
        labels,
        observed,
    ) = _aggregate_pair(comparison)

    gaps = _bootstrap_gaps(
        counts,
        clean_correct,
        overlap_correct,
        config,
        comparison.random_state,
    )

    return tuple(
        _make_estimate(
            comparison,
            metric,
            gaps[metric],
            observed[metric],
            counts,
            labels,
            config,
        )
        for metric in (
            "accuracy",
            "balanced_accuracy",
        )
    )


def analyze_uncertainty(
    experiment,
    *,
    n_bootstrap=DEFAULT_REPETITIONS,
    confidence_level=DEFAULT_CONFIDENCE,
    bootstrap_seed=DEFAULT_BOOTSTRAP_SEED,
):
    """Analyze all comparisons without retraining models."""

    config = _normalize_config(
        n_bootstrap,
        confidence_level,
        bootstrap_seed,
    )

    _require(
        isinstance(experiment, MatchedExperimentResult),
        "Expected a MatchedExperimentResult.",
    )

    models = experiment.config.models
    seeds = experiment.config.seeds

    expected = {
        (model, seed)
        for seed in seeds
        for model in models
    }

    _require(
        bool(expected),
        "No expected comparisons.",
    )

    comparisons = {}

    for pair in experiment.comparisons:
        key = (
            pair.model_name,
            pair.random_state,
        )

        _require(
            key not in comparisons,
            "Duplicate matched comparison.",
        )

        comparisons[key] = pair

    _require(
        set(comparisons) == expected,
        "Missing or unexpected matched comparisons.",
    )

    _require(
        len(experiment.partitions)
        == len(seeds)
        == experiment.n_partitions,
        "Inconsistent matched partition count.",
    )

    _require(
        experiment.n_model_fits
        == experiment.n_evaluations
        == 2 * len(expected),
        "Inconsistent experiment execution counts.",
    )

    partitions = {
        p.random_state: p
        for p in experiment.partitions
    }

    _require(
        set(partitions) == set(seeds),
        "Inconsistent partition seeds.",
    )

    estimates = []

    for seed in seeds:
        partition = partitions[seed]
        shared_test = None

        for model in models:
            pair = comparisons[(model, seed)]

            _require(
                tuple(pair.clean.source_test_indices)
                == tuple(partition.fixed_test_indices),
                "Comparison does not match its fixed-test partition.",
            )

            signature = (
                tuple(pair.clean.source_test_indices),
                tuple(pair.clean.y_true),
                tuple(pair.clean.test_groups),
            )

            if shared_test is None:
                shared_test = signature

            _require(
                signature == shared_test,
                "Models do not share identical fixed-test data.",
            )

            try:
                estimates.extend(
                    bootstrap_comparison(
                        pair,
                        n_bootstrap=config.n_bootstrap,
                        confidence_level=config.confidence_level,
                        bootstrap_seed=config.bootstrap_seed,
                    )
                )

            except UncertaintyError as exc:
                raise UncertaintyError(
                    f"Seed {seed}, model {model}: {exc}"
                ) from exc

    return UncertaintyResult(
        config=config,
        estimates=tuple(estimates),
        n_comparisons=len(expected),
        n_metric_estimates=len(estimates),
    )
