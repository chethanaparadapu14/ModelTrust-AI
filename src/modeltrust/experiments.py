"""Generalized multi-seed classification experiments."""

from collections.abc import Sequence
from dataclasses import dataclass, asdict
from numbers import Integral, Real
from time import perf_counter
import copy
import math

import numpy as np

from modeltrust.validation import ValidatedDataset

from modeltrust.splitting import (
    SplitError,
    split_random_row,
    split_group_separated,
)

from modeltrust.training import (
    TrainingError,
    SUPPORTED_MODELS,
    train_model,
)

from modeltrust.evaluation import (
    EvaluationError,
    EvaluationResult,
    evaluate_predictions,
)


DEFAULT_SEEDS = (42, 123, 202, 340, 512)

STRATEGIES = (
    "stratified_random_row",
    "group_separated",
)


class ExperimentError(ValueError):
    """Invalid configuration or failed experiment."""


@dataclass(frozen=True)
class ExperimentConfig:
    """Normalized experiment configuration."""

    models: tuple[str, ...]
    seeds: tuple[int, ...]
    strategies: tuple[str, ...]
    test_size: float
    n_candidates: int

    def to_dict(self):
        result = asdict(self)

        for field in (
            "models",
            "seeds",
            "strategies",
        ):
            result[field] = list(result[field])

        return result


@dataclass(frozen=True)
class ExperimentRun:
    """Results from one model and one partition."""

    model_name: str
    strategy: str
    random_state: int

    requested_test_size: float
    actual_test_size: float

    train_samples: int
    test_samples: int

    train_groups: int
    test_groups: int
    overlapping_groups: int
    test_group_overlap_fraction: float

    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]

    model_parameters: dict
    preprocessing_parameters: dict

    evaluation: EvaluationResult

    fit_seconds: float
    predict_seconds: float
    evaluation_seconds: float

    def to_dict(self):
        result = asdict(self)

        result["train_indices"] = list(
            self.train_indices
        )

        result["test_indices"] = list(
            self.test_indices
        )

        result["evaluation"] = (
            self.evaluation.to_dict()
        )

        return result


@dataclass(frozen=True)
class ExperimentResult:
    """Complete successful experiment."""

    config: ExperimentConfig

    n_samples: int
    n_features: int
    n_classes: int
    n_groups: int

    objective: str

    runs: tuple[ExperimentRun, ...]

    n_splits: int
    n_model_fits: int
    n_evaluations: int

    runtime_seconds: float

    def to_dict(self):
        return {
            "config": self.config.to_dict(),
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "n_classes": self.n_classes,
            "n_groups": self.n_groups,
            "objective": self.objective,
            "runs": [
                run.to_dict()
                for run in self.runs
            ],
            "n_splits": self.n_splits,
            "n_model_fits": self.n_model_fits,
            "n_evaluations": self.n_evaluations,
            "runtime_seconds": self.runtime_seconds,
        }


def _normalize_configuration(
    dataset,
    models,
    seeds,
    test_size,
    n_candidates,
):
    """Validate configuration before any model fitting."""

    if not isinstance(dataset, ValidatedDataset):
        raise ExperimentError(
            "dataset must be a ValidatedDataset."
        )

    if dataset.objective != "unseen_groups":
        raise ExperimentError(
            "Only unseen_groups is supported."
        )

    if (
        not isinstance(models, Sequence)
        or isinstance(models, (str, bytes))
        or len(models) == 0
    ):
        raise ExperimentError(
            "models must be a nonempty sequence."
        )

    normalized_models = []

    for model in models:

        if (
            not isinstance(model, str)
            or model not in SUPPORTED_MODELS
        ):
            raise ExperimentError(
                f"Unsupported model: {model!r}."
            )

        normalized_models.append(model)

    if len(set(normalized_models)) != len(
        normalized_models
    ):
        raise ExperimentError(
            "Duplicate model names are not allowed."
        )

    if (
        not isinstance(seeds, Sequence)
        or isinstance(seeds, (str, bytes))
        or len(seeds) == 0
    ):
        raise ExperimentError(
            "seeds must be a nonempty sequence."
        )

    normalized_seeds = []

    for seed in seeds:

        if (
            isinstance(seed, (bool, np.bool_))
            or not isinstance(seed, Integral)
            or not 0 <= seed <= 2**32 - 1
        ):
            raise ExperimentError(
                f"Invalid random seed: {seed!r}."
            )

        normalized_seeds.append(int(seed))

    if len(set(normalized_seeds)) != len(
        normalized_seeds
    ):
        raise ExperimentError(
            "Duplicate random seeds are not allowed."
        )

    if (
        isinstance(test_size, (bool, np.bool_))
        or not isinstance(test_size, Real)
        or not 0 < test_size < 1
        or not math.isfinite(float(test_size))
    ):
        raise ExperimentError(
            "test_size must be finite and "
            "strictly between zero and one."
        )

    if (
        isinstance(n_candidates, (bool, np.bool_))
        or not isinstance(n_candidates, Integral)
        or not 1 <= n_candidates <= 10000
    ):
        raise ExperimentError(
            "n_candidates must be an integer "
            "between 1 and 10000."
        )

    return ExperimentConfig(
        models=tuple(normalized_models),
        seeds=tuple(normalized_seeds),
        strategies=STRATEGIES,
        test_size=float(test_size),
        n_candidates=int(n_candidates),
    )


def _generate_split(
    dataset,
    config,
    seed,
    strategy,
):
    """Generate one partition for all selected models."""

    try:

        if strategy == "stratified_random_row":

            split = split_random_row(
                dataset,
                test_size=config.test_size,
                random_state=seed,
            )

        elif strategy == "group_separated":

            split = split_group_separated(
                dataset,
                test_size=config.test_size,
                random_state=seed,
                n_candidates=config.n_candidates,
            )

        else:
            raise ExperimentError(
                f"Unknown strategy: {strategy}."
            )

    except SplitError as exc:

        raise ExperimentError(
            f"Splitting failed: seed={seed}, "
            f"strategy={strategy}: {exc}"
        ) from exc

    if (
        split.strategy != strategy
        or split.random_state != seed
    ):
        raise ExperimentError(
            f"Inconsistent split metadata: "
            f"seed={seed}, strategy={strategy}."
        )

    if (
        strategy == "group_separated"
        and split.overlapping_groups != 0
    ):
        raise ExperimentError(
            f"Unexpected group overlap: "
            f"seed={seed}, strategy={strategy}."
        )

    if set(split.train_indices).intersection(
        split.test_indices
    ):
        raise ExperimentError(
            f"Unexpected row overlap: "
            f"seed={seed}, strategy={strategy}."
        )

    return split


def _execute_run(
    dataset,
    split,
    model_name,
):
    """Train and evaluate one model configuration."""

    context = (
        f"seed={split.random_state}, "
        f"strategy={split.strategy}, "
        f"model={model_name}"
    )

    try:

        trained = train_model(
            dataset,
            split,
            model_name=model_name,
        )

    except TrainingError as exc:

        raise ExperimentError(
            f"Training failed: {context}: {exc}"
        ) from exc

    if (
        trained.model_name != model_name
        or trained.strategy != split.strategy
        or trained.random_state != split.random_state
        or trained.train_samples != split.train_samples
        or trained.test_samples != split.test_samples
        or trained.test_indices != split.test_indices
    ):
        raise ExperimentError(
            f"Inconsistent training metadata: {context}."
        )

    expected_labels = tuple(
        dataset.y.iloc[
            list(split.test_indices)
        ].tolist()
    )

    if trained.y_true != expected_labels:

        raise ExperimentError(
            f"Testing label alignment failed: {context}."
        )

    evaluation_start = perf_counter()

    try:

        evaluated = evaluate_predictions(
            trained
        )

    except EvaluationError as exc:

        raise ExperimentError(
            f"Evaluation failed: {context}: {exc}"
        ) from exc

    evaluation_seconds = (
        perf_counter() - evaluation_start
    )

    if (
        evaluated.model_name != model_name
        or evaluated.strategy != split.strategy
        or evaluated.random_state != split.random_state
        or evaluated.train_samples != split.train_samples
        or evaluated.test_samples != split.test_samples
        or evaluated.training_warnings
            != trained.training_warnings
        or evaluated.converged != trained.converged
    ):
        raise ExperimentError(
            f"Inconsistent evaluation metadata: {context}."
        )

    return ExperimentRun(
        model_name=model_name,
        strategy=split.strategy,
        random_state=split.random_state,

        requested_test_size=split.requested_test_size,
        actual_test_size=split.actual_test_size,

        train_samples=split.train_samples,
        test_samples=split.test_samples,

        train_groups=split.train_groups,
        test_groups=split.test_groups,
        overlapping_groups=split.overlapping_groups,
        test_group_overlap_fraction=(
            split.test_group_overlap_fraction
        ),

        train_indices=tuple(split.train_indices),
        test_indices=tuple(split.test_indices),

        model_parameters=copy.deepcopy(
            trained.model_parameters
        ),

        preprocessing_parameters=copy.deepcopy(
            trained.preprocessing_parameters
        ),

        evaluation=evaluated,

        fit_seconds=trained.fit_seconds,
        predict_seconds=trained.predict_seconds,
        evaluation_seconds=evaluation_seconds,
    )


def run_experiment(
    dataset,
    *,
    models=SUPPORTED_MODELS,
    seeds=DEFAULT_SEEDS,
    test_size=0.30,
    n_candidates=100,
):
    """Execute a complete multi-seed experiment.

    Each partition is generated once and reused
    across selected models.

    Failed configurations terminate the experiment.
    """

    start = perf_counter()

    config = _normalize_configuration(
        dataset,
        models,
        seeds,
        test_size,
        n_candidates,
    )

    runs = []

    n_splits = 0

    for seed in config.seeds:

        for strategy in config.strategies:

            split = _generate_split(
                dataset,
                config,
                seed,
                strategy,
            )

            n_splits += 1

            for model_name in config.models:

                run = _execute_run(
                    dataset,
                    split,
                    model_name,
                )

                runs.append(run)

    expected_keys = [
        (seed, strategy, model)
        for seed in config.seeds
        for strategy in config.strategies
        for model in config.models
    ]

    actual_keys = [
        (
            run.random_state,
            run.strategy,
            run.model_name,
        )
        for run in runs
    ]

    expected_splits = (
        len(config.seeds)
        * len(config.strategies)
    )

    if n_splits != expected_splits:

        raise ExperimentError(
            "Unexpected number of generated splits."
        )

    if actual_keys != expected_keys:

        raise ExperimentError(
            "Incomplete or inconsistent experiment."
        )

    return ExperimentResult(
        config=config,

        n_samples=dataset.n_samples,
        n_features=dataset.n_features,
        n_classes=dataset.n_classes,
        n_groups=dataset.n_groups,

        objective=dataset.objective,

        runs=tuple(runs),

        n_splits=n_splits,
        n_model_fits=len(runs),
        n_evaluations=len(runs),

        runtime_seconds=perf_counter() - start,
    )
