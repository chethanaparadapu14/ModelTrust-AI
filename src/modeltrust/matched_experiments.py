"""Matched fixed-test model evaluation and descriptive analysis."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from numbers import Integral, Real
from statistics import mean, pstdev
from time import perf_counter
import math

import numpy as np

from modeltrust.validation import ValidatedDataset
from modeltrust.splitting import _build_split_result
from modeltrust.training import SUPPORTED_MODELS, train_model
from modeltrust.evaluation import evaluate_predictions
from modeltrust.matched import (
    MatchedEvaluationError,
    MatchedPartition,
    build_matched_partition,
)


DEFAULT_SEEDS = (42, 123, 202, 340, 512)
SIGN_TOLERANCE = 1e-12


def _require(condition, message):
    if not condition:
        raise MatchedEvaluationError(message)


def _native(value):
    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return _native(value.tolist())

    if isinstance(value, dict):
        return {
            _native(k): _native(v)
            for k, v in value.items()
        }

    if isinstance(value, (tuple, list)):
        return [_native(v) for v in value]

    return value


@dataclass(frozen=True)
class MatchedConfig:
    models: tuple
    seeds: tuple
    test_size: float
    fixed_test_fraction: float
    n_candidates: int


@dataclass(frozen=True)
class MatchedConditionResult:
    condition: str
    internal_adapter_strategy: str

    source_indices: tuple
    source_test_indices: tuple
    local_test_indices: tuple

    y_true: tuple
    y_pred: tuple
    test_groups: tuple

    model_parameters: dict
    preprocessing_parameters: dict
    evaluation: dict

    fit_seconds: float
    predict_seconds: float

    @property
    def accuracy(self):
        return self.evaluation["accuracy"]

    @property
    def balanced_accuracy(self):
        return self.evaluation["balanced_accuracy"]

    def to_dict(self):
        return _native(asdict(self))


@dataclass(frozen=True)
class MatchedComparison:
    model_name: str
    random_state: int
    clean: MatchedConditionResult
    overlap: MatchedConditionResult
    accuracy_gap_pp: float
    balanced_accuracy_gap_pp: float


@dataclass(frozen=True)
class MatchedSummary:
    model_name: str
    metric_name: str
    n_seeds: int
    mean_clean: float
    mean_overlap: float
    mean_gap_pp: float
    gap_sd_pp: float
    min_gap_pp: float
    max_gap_pp: float
    positive_gap_count: int
    negative_gap_count: int
    zero_gap_count: int


@dataclass(frozen=True)
class MatchedExperimentResult:
    config: MatchedConfig
    partitions: tuple[MatchedPartition, ...]
    comparisons: tuple[MatchedComparison, ...]
    summaries: tuple[MatchedSummary, ...]
    n_partitions: int
    n_model_fits: int
    n_evaluations: int
    runtime_seconds: float

    def to_dict(self):
        return _native(asdict(self))


def _normalize_config(
    dataset,
    models,
    seeds,
    test_size,
    fixed_test_fraction,
    n_candidates,
):
    _require(
        isinstance(dataset, ValidatedDataset),
        "Expected a ValidatedDataset.",
    )

    _require(
        dataset.objective == "unseen_groups",
        "Only unseen_groups is supported.",
    )

    _require(
        isinstance(models, Sequence)
        and not isinstance(models, (str, bytes))
        and len(models) > 0,
        "models must be a nonempty sequence.",
    )

    models = tuple(models)

    for model in models:
        _require(
            isinstance(model, str)
            and model in SUPPORTED_MODELS,
            f"Unsupported model: {model!r}.",
        )

    _require(
        len(set(models)) == len(models),
        "Duplicate models are not permitted.",
    )

    _require(
        isinstance(seeds, Sequence)
        and not isinstance(seeds, (str, bytes))
        and len(seeds) > 0,
        "seeds must be a nonempty sequence.",
    )

    for seed in seeds:
        _require(
            isinstance(seed, Integral)
            and not isinstance(seed, (bool, np.bool_))
            and 0 <= seed <= 2**32 - 1,
            f"Invalid random seed: {seed!r}.",
        )

    seeds = tuple(int(seed) for seed in seeds)

    _require(
        len(set(seeds)) == len(seeds),
        "Duplicate seeds are not permitted.",
    )

    for name, value in (
        ("test_size", test_size),
        ("fixed_test_fraction", fixed_test_fraction),
    ):
        _require(
            isinstance(value, Real)
            and not isinstance(value, (bool, np.bool_))
            and math.isfinite(value)
            and 0 < value < 1,
            f"{name} must be finite and between zero and one.",
        )

    _require(
        isinstance(n_candidates, Integral)
        and not isinstance(n_candidates, (bool, np.bool_))
        and 1 <= n_candidates <= 10000,
        "Invalid n_candidates.",
    )

    return MatchedConfig(
        models=models,
        seeds=seeds,
        test_size=float(test_size),
        fixed_test_fraction=float(fixed_test_fraction),
        n_candidates=int(n_candidates),
    )


def _prepare_condition(dataset, partition, condition):
    """Build an isolated dataset containing train and fixed-test rows."""

    if condition == "clean":
        train = partition.clean_train_indices
        strategy = "group_separated"

    elif condition == "overlap":
        train = partition.overlap_train_indices
        strategy = "stratified_random_row"

    else:
        raise MatchedEvaluationError(
            f"Unsupported condition: {condition!r}"
        )

    fixed = partition.fixed_test_indices
    source_indices = train + fixed
    positions = list(source_indices)

    subset = replace(
        dataset,
        X=dataset.X.iloc[positions].copy(deep=True).reset_index(drop=True),
        y=dataset.y.iloc[positions].copy(deep=True).reset_index(drop=True),
        groups=dataset.groups.iloc[positions].copy(deep=True).reset_index(drop=True),
    )

    local_train = np.arange(len(train), dtype=int)

    local_test = np.arange(
        len(train),
        len(source_indices),
        dtype=int,
    )

    _require(
        subset.n_samples == len(source_indices),
        "Matched subset dimensions are inconsistent.",
    )

    split = _build_split_result(
        subset,
        local_train,
        local_test,
        strategy=strategy,
        test_size=len(fixed) / len(source_indices),
        random_state=partition.random_state,
    )

    return subset, split, source_indices


def _evaluate_condition(dataset, partition, model, condition):
    subset, split, source_indices = _prepare_condition(
        dataset,
        partition,
        condition,
    )

    training = train_model(
        subset,
        split,
        model_name=model,
    )

    evaluation = evaluate_predictions(training)

    local_test = tuple(int(i) for i in training.test_indices)

    source_test = tuple(
        source_indices[i] for i in local_test
    )

    _require(
        source_test == partition.fixed_test_indices,
        "Fixed-test prediction alignment failed.",
    )

    y_true = tuple(_native(training.y_true))
    y_pred = tuple(_native(training.y_pred))

    expected_labels = tuple(
        _native(dataset.y.iloc[list(source_test)].tolist())
    )

    _require(
        y_true == expected_labels,
        "Actual testing labels are inconsistent.",
    )

    test_groups = tuple(
        _native(dataset.groups.iloc[list(source_test)].tolist())
    )

    metrics = evaluation.to_dict()

    # This strategy is an internal compatibility adapter,
    # not the actual matched sampling protocol.
    metrics.pop("strategy", None)

    return MatchedConditionResult(
        condition=condition,
        internal_adapter_strategy=split.strategy,
        source_indices=source_indices,
        source_test_indices=source_test,
        local_test_indices=local_test,
        y_true=y_true,
        y_pred=y_pred,
        test_groups=test_groups,
        model_parameters=_native(training.model_parameters),
        preprocessing_parameters=_native(
            training.preprocessing_parameters
        ),
        evaluation=_native(metrics),
        fit_seconds=float(training.fit_seconds),
        predict_seconds=float(training.predict_seconds),
    )


def _summarize(comparisons, models):
    summaries = []

    for model in models:
        selected = [
            pair for pair in comparisons
            if pair.model_name == model
        ]

        for metric in ("accuracy", "balanced_accuracy"):
            clean_scores = [
                getattr(pair.clean, metric)
                for pair in selected
            ]

            overlap_scores = [
                getattr(pair.overlap, metric)
                for pair in selected
            ]

            gaps = [
                (overlap - clean) * 100
                for clean, overlap in zip(
                    clean_scores, overlap_scores
                )
            ]

            positive = sum(
                gap > SIGN_TOLERANCE for gap in gaps
            )

            negative = sum(
                gap < -SIGN_TOLERANCE for gap in gaps
            )

            zero = len(gaps) - positive - negative

            summaries.append(
                MatchedSummary(
                    model_name=model,
                    metric_name=metric,
                    n_seeds=len(gaps),
                    mean_clean=mean(clean_scores),
                    mean_overlap=mean(overlap_scores),
                    mean_gap_pp=mean(gaps),
                    gap_sd_pp=pstdev(gaps),
                    min_gap_pp=min(gaps),
                    max_gap_pp=max(gaps),
                    positive_gap_count=positive,
                    negative_gap_count=negative,
                    zero_gap_count=zero,
                )
            )

    return tuple(summaries)


def run_matched_experiment(
    dataset,
    *,
    models=SUPPORTED_MODELS,
    seeds=DEFAULT_SEEDS,
    test_size=0.30,
    fixed_test_fraction=0.50,
    n_candidates=100,
):
    """Evaluate clean and overlap conditions on identical test rows."""

    started = perf_counter()

    config = _normalize_config(
        dataset,
        models,
        seeds,
        test_size,
        fixed_test_fraction,
        n_candidates,
    )

    # Verify all partitions before starting any model training.
    partitions = tuple(
        build_matched_partition(
            dataset,
            random_state=seed,
            test_size=config.test_size,
            fixed_test_fraction=config.fixed_test_fraction,
            n_candidates=config.n_candidates,
        )
        for seed in config.seeds
    )

    if "knn" in config.models:
        for partition in partitions:
            _require(
                partition.train_samples >= 5,
                "KNN requires at least five training observations.",
            )

    comparisons = []

    for partition in partitions:
        for model in config.models:
            try:
                clean = _evaluate_condition(
                    dataset, partition, model, "clean"
                )

                overlap = _evaluate_condition(
                    dataset, partition, model, "overlap"
                )

                _require(
                    clean.source_test_indices
                    == overlap.source_test_indices,
                    "Matched test indices differ.",
                )

                _require(
                    clean.y_true == overlap.y_true,
                    "Matched testing labels differ.",
                )

                _require(
                    clean.test_groups == overlap.test_groups,
                    "Matched testing groups differ.",
                )

                _require(
                    clean.model_parameters
                    == overlap.model_parameters,
                    "Model parameters differ.",
                )

                _require(
                    clean.preprocessing_parameters
                    == overlap.preprocessing_parameters,
                    "Preprocessing parameters differ.",
                )

            except Exception as exc:
                raise MatchedEvaluationError(
                    f"Seed {partition.random_state}, "
                    f"model {model}: {exc}"
                ) from exc

            comparisons.append(
                MatchedComparison(
                    model_name=model,
                    random_state=partition.random_state,
                    clean=clean,
                    overlap=overlap,
                    accuracy_gap_pp=(
                        overlap.accuracy - clean.accuracy
                    ) * 100,
                    balanced_accuracy_gap_pp=(
                        overlap.balanced_accuracy
                        - clean.balanced_accuracy
                    ) * 100,
                )
            )

    comparisons = tuple(comparisons)

    return MatchedExperimentResult(
        config=config,
        partitions=partitions,
        comparisons=comparisons,
        summaries=_summarize(comparisons, config.models),
        n_partitions=len(partitions),
        n_model_fits=2 * len(comparisons),
        n_evaluations=2 * len(comparisons),
        runtime_seconds=perf_counter() - started,
    )
