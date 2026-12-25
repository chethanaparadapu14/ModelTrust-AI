"""Descriptive split-sensitivity analysis."""

from dataclasses import dataclass, asdict
from numbers import Integral, Real
from statistics import mean, pstdev
from itertools import product
import math

import numpy as np

from modeltrust.experiments import (
    ExperimentConfig,
    ExperimentResult,
    ExperimentRun,
    STRATEGIES,
)

from modeltrust.training import SUPPORTED_MODELS

from modeltrust.evaluation import EvaluationResult


SIGN_TOLERANCE = 1e-12

METRICS = (
    "accuracy",
    "balanced_accuracy",
)


class SensitivityError(ValueError):
    """Invalid split-sensitivity input."""


@dataclass(frozen=True)
class SeedComparison:
    """Paired results for one model and seed."""

    model_name: str
    random_state: int

    random_row_accuracy: float
    group_separated_accuracy: float
    accuracy_gap: float

    random_row_balanced_accuracy: float
    group_separated_balanced_accuracy: float
    balanced_accuracy_gap: float

    random_row_test_samples: int
    group_separated_test_samples: int

    random_row_overlapping_groups: int
    group_separated_overlapping_groups: int

    def to_dict(self):

        result = asdict(self)

        result["accuracy_gap_pp"] = (
            self.accuracy_gap * 100
        )

        result["balanced_accuracy_gap_pp"] = (
            self.balanced_accuracy_gap * 100
        )

        return result


@dataclass(frozen=True)
class MetricSensitivity:
    """Descriptive statistics for one metric."""

    metric_name: str

    n_pairs: int

    mean_random_row: float
    mean_group_separated: float

    mean_gap: float
    gap_sd: float
    min_gap: float
    max_gap: float

    positive_gap_count: int
    negative_gap_count: int
    zero_gap_count: int

    @property
    def mean_gap_pp(self):
        return self.mean_gap * 100

    @property
    def gap_sd_pp(self):
        return self.gap_sd * 100

    @property
    def min_gap_pp(self):
        return self.min_gap * 100

    @property
    def max_gap_pp(self):
        return self.max_gap * 100

    def to_dict(self):

        result = asdict(self)

        result.update({
            "mean_gap_pp": self.mean_gap_pp,
            "gap_sd_pp": self.gap_sd_pp,
            "min_gap_pp": self.min_gap_pp,
            "max_gap_pp": self.max_gap_pp,
        })

        return result


@dataclass(frozen=True)
class ModelSensitivity:
    """Complete sensitivity analysis for one model."""

    model_name: str

    comparisons: tuple[SeedComparison, ...]

    accuracy: MetricSensitivity

    balanced_accuracy: MetricSensitivity

    def to_dict(self):

        return {
            "model_name": self.model_name,
            "comparisons": [
                comparison.to_dict()
                for comparison in self.comparisons
            ],
            "accuracy": self.accuracy.to_dict(),
            "balanced_accuracy": (
                self.balanced_accuracy.to_dict()
            ),
        }


@dataclass(frozen=True)
class SensitivityResult:
    """Complete descriptive sensitivity analysis."""

    n_samples: int
    n_features: int
    n_classes: int
    n_groups: int

    objective: str

    models: tuple[str, ...]
    seeds: tuple[int, ...]

    requested_test_size: float
    n_candidates: int

    model_results: tuple[ModelSensitivity, ...]

    n_pairs: int

    sign_tolerance: float

    standard_deviation_ddof: int

    def to_dict(self):

        return {
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "n_classes": self.n_classes,
            "n_groups": self.n_groups,
            "objective": self.objective,
            "models": list(self.models),
            "seeds": list(self.seeds),
            "requested_test_size": (
                self.requested_test_size
            ),
            "n_candidates": self.n_candidates,
            "model_results": [
                model.to_dict()
                for model in self.model_results
            ],
            "n_pairs": self.n_pairs,
            "sign_tolerance": self.sign_tolerance,
            "standard_deviation_ddof": (
                self.standard_deviation_ddof
            ),
        }


def _validate_integer(
    value,
    name,
    minimum=0,
    maximum=None,
):

    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or value < minimum
        or (
            maximum is not None
            and value > maximum
        )
    ):

        raise SensitivityError(
            f"Invalid integer {name}: {value!r}."
        )

    return int(value)


def _validate_metric(value, name):

    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not 0 <= value <= 1
        or not math.isfinite(float(value))
    ):

        raise SensitivityError(
            f"Invalid metric {name}: {value!r}."
        )

    return float(value)


def _validate_configuration(experiment):

    if not isinstance(
        experiment,
        ExperimentResult,
    ):

        raise SensitivityError(
            "Expected an ExperimentResult."
        )

    if experiment.objective != "unseen_groups":

        raise SensitivityError(
            "Only unseen_groups is supported."
        )

    config = experiment.config

    if not isinstance(
        config,
        ExperimentConfig,
    ):

        raise SensitivityError(
            "Invalid experiment configuration."
        )

    if (
        not isinstance(config.models, tuple)
        or not config.models
    ):

        raise SensitivityError(
            "Models must be a nonempty tuple."
        )

    for model in config.models:

        if (
            not isinstance(model, str)
            or model not in SUPPORTED_MODELS
        ):

            raise SensitivityError(
                f"Unsupported model: {model!r}."
            )

    if len(set(config.models)) != len(
        config.models
    ):

        raise SensitivityError(
            "Duplicate configured models."
        )

    if (
        not isinstance(config.seeds, tuple)
        or not config.seeds
    ):

        raise SensitivityError(
            "Seeds must be a nonempty tuple."
        )

    for seed in config.seeds:

        _validate_integer(
            seed,
            "random seed",
            minimum=0,
            maximum=2**32 - 1,
        )

    if len(set(config.seeds)) != len(
        config.seeds
    ):

        raise SensitivityError(
            "Duplicate configured seeds."
        )

    if config.strategies != STRATEGIES:

        raise SensitivityError(
            "Invalid configured splitting strategies."
        )

    test_size = _validate_metric(
        config.test_size,
        "requested test size",
    )

    if not 0 < test_size < 1:

        raise SensitivityError(
            "Requested test size must be "
            "strictly between zero and one."
        )

    _validate_integer(
        config.n_candidates,
        "n_candidates",
        minimum=1,
        maximum=10000,
    )

    n_samples = _validate_integer(
        experiment.n_samples,
        "dataset samples",
        minimum=2,
    )

    _validate_integer(
        experiment.n_features,
        "dataset features",
        minimum=1,
    )

    _validate_integer(
        experiment.n_classes,
        "dataset classes",
        minimum=2,
        maximum=n_samples,
    )

    _validate_integer(
        experiment.n_groups,
        "dataset groups",
        minimum=2,
        maximum=n_samples,
    )

    expected_splits = (
        len(config.seeds)
        * len(STRATEGIES)
    )

    expected_runs = (
        expected_splits
        * len(config.models)
    )

    for field, expected in (
        ("n_splits", expected_splits),
        ("n_model_fits", expected_runs),
        ("n_evaluations", expected_runs),
    ):

        actual = _validate_integer(
            getattr(experiment, field),
            field,
            minimum=1,
        )

        if actual != expected:

            raise SensitivityError(
                f"Inconsistent {field}: "
                f"expected {expected}, got {actual}."
            )

    if not isinstance(
        experiment.runs,
        tuple,
    ):

        raise SensitivityError(
            "Experiment runs must be a tuple."
        )

    if len(experiment.runs) != expected_runs:

        raise SensitivityError(
            "Unexpected number of experiment runs."
        )

    return config


def _validate_indices(
    indices,
    expected_count,
    n_samples,
    context,
):

    if not isinstance(indices, tuple):

        raise SensitivityError(
            f"Invalid index container: {context}."
        )

    if len(indices) != expected_count:

        raise SensitivityError(
            f"Index count mismatch: {context}."
        )

    normalized = set()

    for index in indices:

        index = _validate_integer(
            index,
            f"row index ({context})",
            minimum=0,
            maximum=n_samples - 1,
        )

        if index in normalized:

            raise SensitivityError(
                f"Duplicate row index: {context}."
            )

        normalized.add(index)

    return normalized


def _validate_run(
    experiment,
    run,
):

    if not isinstance(run, ExperimentRun):

        raise SensitivityError(
            "Invalid experiment run."
        )

    config = experiment.config

    if (
        not isinstance(run.model_name, str)
        or run.model_name not in config.models
    ):

        raise SensitivityError(
            "Unexpected run model."
        )

    if (
        not isinstance(run.strategy, str)
        or run.strategy not in config.strategies
    ):

        raise SensitivityError(
            "Unexpected run strategy."
        )

    seed = _validate_integer(
        run.random_state,
        "run random seed",
        maximum=2**32 - 1,
    )

    if seed not in config.seeds:

        raise SensitivityError(
            f"Unexpected run seed: {seed}."
        )

    context = (
        f"model={run.model_name}, "
        f"seed={seed}, "
        f"strategy={run.strategy}"
    )

    n_samples = experiment.n_samples

    train_samples = _validate_integer(
        run.train_samples,
        f"train samples ({context})",
        minimum=1,
        maximum=n_samples,
    )

    test_samples = _validate_integer(
        run.test_samples,
        f"test samples ({context})",
        minimum=1,
        maximum=n_samples,
    )

    if train_samples + test_samples != n_samples:

        raise SensitivityError(
            f"Inconsistent sample counts: {context}."
        )

    if min(
        train_samples,
        test_samples,
    ) < experiment.n_classes:

        raise SensitivityError(
            f"Insufficient class coverage capacity: "
            f"{context}."
        )

    train_groups = _validate_integer(
        run.train_groups,
        f"train groups ({context})",
        minimum=1,
        maximum=min(
            experiment.n_groups,
            train_samples,
        ),
    )

    test_groups = _validate_integer(
        run.test_groups,
        f"test groups ({context})",
        minimum=1,
        maximum=min(
            experiment.n_groups,
            test_samples,
        ),
    )

    overlap = _validate_integer(
        run.overlapping_groups,
        f"overlapping groups ({context})",
        minimum=0,
        maximum=min(
            train_groups,
            test_groups,
        ),
    )

    if (
        train_groups + test_groups - overlap
        != experiment.n_groups
    ):

        raise SensitivityError(
            f"Inconsistent group counts: {context}."
        )

    if (
        run.strategy == "group_separated"
        and overlap != 0
    ):

        raise SensitivityError(
            f"Group-separated overlap: {context}."
        )

    overlap_fraction = _validate_metric(
        run.test_group_overlap_fraction,
        f"group overlap fraction ({context})",
    )

    if not math.isclose(
        overlap_fraction,
        overlap / test_groups,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):

        raise SensitivityError(
            f"Inconsistent overlap fraction: {context}."
        )

    requested_size = _validate_metric(
        run.requested_test_size,
        f"requested test size ({context})",
    )

    actual_size = _validate_metric(
        run.actual_test_size,
        f"actual test size ({context})",
    )

    if requested_size != float(config.test_size):

        raise SensitivityError(
            f"Inconsistent requested test size: "
            f"{context}."
        )

    if not math.isclose(
        actual_size,
        test_samples / n_samples,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):

        raise SensitivityError(
            f"Inconsistent actual test size: {context}."
        )

    train = _validate_indices(
        run.train_indices,
        train_samples,
        n_samples,
        f"train, {context}",
    )

    test = _validate_indices(
        run.test_indices,
        test_samples,
        n_samples,
        f"test, {context}",
    )

    if train.intersection(test):

        raise SensitivityError(
            f"Row overlap detected: {context}."
        )

    if len(train.union(test)) != n_samples:

        raise SensitivityError(
            f"Incomplete partition: {context}."
        )

    evaluated = run.evaluation

    if not isinstance(
        evaluated,
        EvaluationResult,
    ):

        raise SensitivityError(
            f"Invalid evaluation result: {context}."
        )

    for field in (
        "random_state",
        "train_samples",
        "test_samples",
    ):

        _validate_integer(
            getattr(evaluated, field),
            f"evaluation {field} ({context})",
        )

    for field in (
        "model_name",
        "strategy",
        "random_state",
        "train_samples",
        "test_samples",
    ):

        if getattr(evaluated, field) != getattr(
            run,
            field,
        ):

            raise SensitivityError(
                f"Inconsistent evaluation {field}: "
                f"{context}."
            )

    for metric in METRICS:

        _validate_metric(
            getattr(evaluated, metric),
            f"{metric} ({context})",
        )

    return (
        run.model_name,
        seed,
        run.strategy,
    )


def _index_runs(experiment):

    config = _validate_configuration(
        experiment
    )

    indexed = {}

    partitions = {}

    for run in experiment.runs:

        key = _validate_run(
            experiment,
            run,
        )

        if key in indexed:

            raise SensitivityError(
                f"Duplicate experiment run: {key}."
            )

        indexed[key] = run

        partition_key = (
            run.random_state,
            run.strategy,
        )

        partition = (
            run.train_indices,
            run.test_indices,
            run.train_samples,
            run.test_samples,
            run.train_groups,
            run.test_groups,
            run.overlapping_groups,
            run.test_group_overlap_fraction,
            run.actual_test_size,
        )

        if partition_key in partitions:

            if (
                partitions[partition_key]
                != partition
            ):

                raise SensitivityError(
                    "Inconsistent partitions across "
                    f"models: {partition_key}."
                )

        else:

            partitions[partition_key] = partition

    expected_keys = set(product(
        config.models,
        config.seeds,
        config.strategies,
    ))

    if set(indexed) != expected_keys:

        raise SensitivityError(
            "Missing or unexpected experiment runs."
        )

    return indexed


def _build_comparison(
    random_run,
    group_run,
):

    random_accuracy = float(
        random_run.evaluation.accuracy
    )

    group_accuracy = float(
        group_run.evaluation.accuracy
    )

    random_ba = float(
        random_run.evaluation.balanced_accuracy
    )

    group_ba = float(
        group_run.evaluation.balanced_accuracy
    )

    return SeedComparison(
        model_name=random_run.model_name,
        random_state=int(random_run.random_state),

        random_row_accuracy=random_accuracy,
        group_separated_accuracy=group_accuracy,
        accuracy_gap=(
            random_accuracy - group_accuracy
        ),

        random_row_balanced_accuracy=random_ba,
        group_separated_balanced_accuracy=group_ba,
        balanced_accuracy_gap=(
            random_ba - group_ba
        ),

        random_row_test_samples=int(
            random_run.test_samples
        ),

        group_separated_test_samples=int(
            group_run.test_samples
        ),

        random_row_overlapping_groups=int(
            random_run.overlapping_groups
        ),

        group_separated_overlapping_groups=int(
            group_run.overlapping_groups
        ),
    )


def _summarize_metric(
    comparisons,
    metric_name,
):

    if metric_name not in METRICS:

        raise SensitivityError(
            f"Unsupported metric: {metric_name}."
        )

    if not comparisons:

        raise SensitivityError(
            "Cannot summarize empty comparisons."
        )

    random_values = [
        getattr(
            comparison,
            f"random_row_{metric_name}",
        )
        for comparison in comparisons
    ]

    group_values = [
        getattr(
            comparison,
            f"group_separated_{metric_name}",
        )
        for comparison in comparisons
    ]

    gaps = [
        getattr(
            comparison,
            f"{metric_name}_gap",
        )
        for comparison in comparisons
    ]

    random_mean = mean(random_values)
    group_mean = mean(group_values)

    gap_mean = mean(gaps)
    gap_sd = pstdev(gaps)

    positive = sum(
        gap > SIGN_TOLERANCE
        for gap in gaps
    )

    negative = sum(
        gap < -SIGN_TOLERANCE
        for gap in gaps
    )

    zero = sum(
        abs(gap) <= SIGN_TOLERANCE
        for gap in gaps
    )

    if positive + negative + zero != len(gaps):

        raise SensitivityError(
            "Inconsistent gap sign counts."
        )

    if not math.isclose(
        gap_mean,
        random_mean - group_mean,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):

        raise SensitivityError(
            "Inconsistent mean gap."
        )

    statistics = (
        random_mean,
        group_mean,
        gap_mean,
        gap_sd,
        min(gaps),
        max(gaps),
    )

    if not all(
        math.isfinite(value)
        for value in statistics
    ):

        raise SensitivityError(
            "Nonfinite sensitivity statistics."
        )

    return MetricSensitivity(
        metric_name=metric_name,

        n_pairs=len(gaps),

        mean_random_row=random_mean,
        mean_group_separated=group_mean,

        mean_gap=gap_mean,
        gap_sd=gap_sd,
        min_gap=min(gaps),
        max_gap=max(gaps),

        positive_gap_count=positive,
        negative_gap_count=negative,
        zero_gap_count=zero,
    )


def analyze_sensitivity(
    experiment: ExperimentResult,
) -> SensitivityResult:

    """Analyze signed performance gaps across seeds.

    This function does not train or evaluate models.

    Statistics describe the supplied experiment,
    not independent population-level uncertainty.
    """

    indexed = _index_runs(experiment)

    config = experiment.config

    model_results = []

    for model_name in config.models:

        comparisons = []

        for seed in config.seeds:

            random_run = indexed[
                (
                    model_name,
                    seed,
                    "stratified_random_row",
                )
            ]

            group_run = indexed[
                (
                    model_name,
                    seed,
                    "group_separated",
                )
            ]

            comparisons.append(
                _build_comparison(
                    random_run,
                    group_run,
                )
            )

        comparisons = tuple(comparisons)

        model_results.append(
            ModelSensitivity(
                model_name=model_name,

                comparisons=comparisons,

                accuracy=_summarize_metric(
                    comparisons,
                    "accuracy",
                ),

                balanced_accuracy=_summarize_metric(
                    comparisons,
                    "balanced_accuracy",
                ),
            )
        )

    n_pairs = sum(
        len(model.comparisons)
        for model in model_results
    )

    expected_pairs = (
        len(config.models)
        * len(config.seeds)
    )

    if n_pairs != expected_pairs:

        raise SensitivityError(
            "Unexpected number of comparison pairs."
        )

    return SensitivityResult(
        n_samples=int(experiment.n_samples),
        n_features=int(experiment.n_features),
        n_classes=int(experiment.n_classes),
        n_groups=int(experiment.n_groups),

        objective=experiment.objective,

        models=tuple(config.models),

        seeds=tuple(
            int(seed)
            for seed in config.seeds
        ),

        requested_test_size=float(
            config.test_size
        ),

        n_candidates=int(config.n_candidates),

        model_results=tuple(model_results),

        n_pairs=n_pairs,

        sign_tolerance=SIGN_TOLERANCE,

        standard_deviation_ddof=0,
    )
