"""Comprehensive tests for multi-seed experiments."""

import copy
import json

from dataclasses import (
    FrozenInstanceError,
    replace,
)

from itertools import product

import numpy as np
import pandas as pd
import pytest

from sklearn.datasets import make_classification

import modeltrust.experiments as experiments

from modeltrust.experiments import (
    DEFAULT_SEEDS,
    STRATEGIES,
    ExperimentConfig,
    ExperimentError,
    ExperimentResult,
    ExperimentRun,
    run_experiment,
)

from modeltrust.validation import validate_dataset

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
    evaluate_predictions,
)


def make_dataset(n_classes=3, string_labels=False):

    X, y = make_classification(
        n_samples=240,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        n_classes=n_classes,
        random_state=42,
    )

    frame = pd.DataFrame(
        X,
        columns=[
            f"feature_{i + 1}"
            for i in range(6)
        ],
    )

    if string_labels:
        y = np.array([
            f"class_{label}"
            for label in y
        ])

    frame["target"] = y

    frame["group"] = np.repeat(
        np.arange(40),
        6,
    )

    return validate_dataset(
        frame,
        target="target",
        group="group",
        objective="unseen_groups",
    )


@pytest.fixture
def dataset():
    return make_dataset()


@pytest.fixture
def result(dataset):

    return run_experiment(
        dataset,
        seeds=(42, 123),
    )


# ==================================================
# Configuration and execution counts
# ==================================================


def test_default_configuration(dataset):

    result = run_experiment(dataset)

    assert result.config.models == SUPPORTED_MODELS
    assert result.config.seeds == DEFAULT_SEEDS
    assert result.config.strategies == STRATEGIES

    assert result.config.test_size == 0.30
    assert result.config.n_candidates == 100

    assert result.n_splits == 10
    assert result.n_model_fits == 20
    assert result.n_evaluations == 20

    assert len(result.runs) == 20


@pytest.mark.parametrize(
    "models",
    [
        ("logistic_regression",),
        ("knn",),
        ("logistic_regression", "knn"),
        ("knn", "logistic_regression"),
    ],
)
@pytest.mark.parametrize(
    "seeds",
    [
        (42,),
        (123, 42),
        (42, 123, 202),
    ],
)
def test_configuration_counts(
    dataset,
    models,
    seeds,
):

    result = run_experiment(
        dataset,
        models=models,
        seeds=seeds,
    )

    assert result.n_splits == 2 * len(seeds)

    expected = (
        2 * len(models) * len(seeds)
    )

    assert result.n_model_fits == expected
    assert result.n_evaluations == expected
    assert len(result.runs) == expected

    actual_keys = [
        (
            run.random_state,
            run.strategy,
            run.model_name,
        )
        for run in result.runs
    ]

    expected_keys = list(
        product(
            seeds,
            STRATEGIES,
            models,
        )
    )

    assert actual_keys == expected_keys
    assert len(set(actual_keys)) == expected


def test_dataset_metadata(result):

    assert isinstance(result, ExperimentResult)

    assert isinstance(
        result.config,
        ExperimentConfig,
    )

    assert result.n_samples == 240
    assert result.n_features == 6
    assert result.n_classes == 3
    assert result.n_groups == 40
    assert result.objective == "unseen_groups"

    assert all(
        isinstance(run, ExperimentRun)
        for run in result.runs
    )


def test_numpy_configuration_normalization(dataset):

    result = run_experiment(
        dataset,
        models=["knn"],
        seeds=[np.int64(42)],
        test_size=np.float64(0.30),
        n_candidates=np.int64(20),
    )

    assert type(result.config.seeds[0]) is int
    assert type(result.config.test_size) is float
    assert type(result.config.n_candidates) is int


@pytest.mark.parametrize(
    "seed",
    [0, 2**32 - 1],
)
def test_seed_boundaries(dataset, seed):

    result = run_experiment(
        dataset,
        models=("knn",),
        seeds=(seed,),
    )

    assert result.config.seeds == (seed,)
    assert len(result.runs) == 2


@pytest.mark.parametrize(
    "test_size",
    [0.20, 0.40],
)
def test_custom_test_size(dataset, test_size):

    result = run_experiment(
        dataset,
        models=("knn",),
        seeds=(42,),
        test_size=test_size,
    )

    assert result.config.test_size == test_size

    for run in result.runs:

        assert (
            run.requested_test_size
            == test_size
        )

        assert run.actual_test_size == pytest.approx(
            run.test_samples / result.n_samples
        )


# ==================================================
# Invalid configurations
# ==================================================


@pytest.mark.parametrize(
    "kwargs",
    [
        {"models": None},
        {"models": []},
        {"models": "knn"},
        {"models": b"knn"},
        {"models": {"knn"}},
        {"models": [123]},
        {"models": ["unknown"]},
        {"models": ["knn", "knn"]},
        {"models": ["knn", "unknown"]},

        {"seeds": None},
        {"seeds": []},
        {"seeds": "42"},
        {"seeds": b"42"},
        {"seeds": {42}},
        {"seeds": [True]},
        {"seeds": [np.bool_(False)]},
        {"seeds": [-1]},
        {"seeds": [2**32]},
        {"seeds": [42.0]},
        {"seeds": ["42"]},
        {"seeds": [42, 42]},
        {"seeds": [42, -1]},

        {"test_size": None},
        {"test_size": True},
        {"test_size": np.bool_(False)},
        {"test_size": 0},
        {"test_size": 1},
        {"test_size": -0.1},
        {"test_size": 1.1},
        {"test_size": "0.3"},
        {"test_size": float("nan")},
        {"test_size": float("inf")},
        {"test_size": float("-inf")},

        {"n_candidates": None},
        {"n_candidates": True},
        {"n_candidates": np.bool_(False)},
        {"n_candidates": 0},
        {"n_candidates": -1},
        {"n_candidates": 10001},
        {"n_candidates": 100.0},
        {"n_candidates": "100"},
    ],
)
def test_invalid_configuration_before_execution(
    dataset,
    monkeypatch,
    kwargs,
):

    def forbidden(*args, **kwargs):

        pytest.fail(
            "Invalid configuration started execution."
        )

    monkeypatch.setattr(
        experiments,
        "split_random_row",
        forbidden,
    )

    monkeypatch.setattr(
        experiments,
        "split_group_separated",
        forbidden,
    )

    monkeypatch.setattr(
        experiments,
        "train_model",
        forbidden,
    )

    monkeypatch.setattr(
        experiments,
        "evaluate_predictions",
        forbidden,
    )

    with pytest.raises(ExperimentError):

        run_experiment(
            dataset,
            **kwargs,
        )


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        {},
        [],
        "dataset.csv",
        123,
    ],
)
def test_invalid_dataset_type(invalid):

    with pytest.raises(
        ExperimentError,
        match="ValidatedDataset",
    ):

        run_experiment(invalid)


def test_invalid_objective(dataset):

    invalid = copy.copy(dataset)

    invalid.objective = "unseen_rows"

    with pytest.raises(
        ExperimentError,
        match="unseen_groups",
    ):

        run_experiment(invalid)


# ==================================================
# Actual execution counts and split reuse
# ==================================================


def test_actual_execution_counts(
    dataset,
    monkeypatch,
):

    counts = {
        "random": 0,
        "group": 0,
        "training": 0,
        "evaluation": 0,
    }

    def random_spy(*args, **kwargs):

        counts["random"] += 1

        return split_random_row(
            *args,
            **kwargs,
        )

    def group_spy(*args, **kwargs):

        counts["group"] += 1

        return split_group_separated(
            *args,
            **kwargs,
        )

    def training_spy(*args, **kwargs):

        counts["training"] += 1

        return train_model(
            *args,
            **kwargs,
        )

    def evaluation_spy(*args, **kwargs):

        counts["evaluation"] += 1

        return evaluate_predictions(
            *args,
            **kwargs,
        )

    monkeypatch.setattr(
        experiments,
        "split_random_row",
        random_spy,
    )

    monkeypatch.setattr(
        experiments,
        "split_group_separated",
        group_spy,
    )

    monkeypatch.setattr(
        experiments,
        "train_model",
        training_spy,
    )

    monkeypatch.setattr(
        experiments,
        "evaluate_predictions",
        evaluation_spy,
    )

    result = run_experiment(
        dataset,
        seeds=(42, 123, 202),
    )

    assert counts == {
        "random": 3,
        "group": 3,
        "training": 12,
        "evaluation": 12,
    }

    assert result.n_splits == 6
    assert result.n_model_fits == 12
    assert result.n_evaluations == 12


def test_same_split_object_reused(
    dataset,
    monkeypatch,
):

    observed = {}

    def training_spy(
        dataset,
        split,
        *,
        model_name,
    ):

        key = (
            split.random_state,
            split.strategy,
        )

        observed.setdefault(
            key,
            [],
        ).append(split)

        return train_model(
            dataset,
            split,
            model_name=model_name,
        )

    monkeypatch.setattr(
        experiments,
        "train_model",
        training_spy,
    )

    run_experiment(
        dataset,
        seeds=(42, 123),
    )

    assert len(observed) == 4

    for partitions in observed.values():

        assert len(partitions) == 2

        assert partitions[0] is partitions[1]


def test_partition_integrity(dataset, result):

    for run in result.runs:

        train = set(run.train_indices)
        test = set(run.test_indices)

        assert not train.intersection(test)

        assert train.union(test) == set(
            range(dataset.n_samples)
        )

        assert len(train) == run.train_samples
        assert len(test) == run.test_samples

        train_groups = set(
            dataset.groups.iloc[
                list(run.train_indices)
            ]
        )

        test_groups = set(
            dataset.groups.iloc[
                list(run.test_indices)
            ]
        )

        overlap = train_groups.intersection(
            test_groups
        )

        assert len(train_groups) == run.train_groups
        assert len(test_groups) == run.test_groups

        assert len(overlap) == run.overlapping_groups

        assert run.test_group_overlap_fraction == (
            pytest.approx(
                len(overlap) / len(test_groups)
            )
        )

        if run.strategy == "group_separated":

            assert not overlap


def test_candidate_configuration_forwarded(
    dataset,
    monkeypatch,
):

    observed = []

    def group_spy(*args, **kwargs):

        observed.append(
            kwargs["n_candidates"]
        )

        return split_group_separated(
            *args,
            **kwargs,
        )

    monkeypatch.setattr(
        experiments,
        "split_group_separated",
        group_spy,
    )

    run_experiment(
        dataset,
        seeds=(42, 123),
        n_candidates=25,
    )

    assert observed == [25, 25]


# ==================================================
# Independent direct-module comparisons
# ==================================================


@pytest.mark.parametrize(
    "n_classes",
    [2, 3],
)
@pytest.mark.parametrize(
    "string_labels",
    [False, True],
)
@pytest.mark.parametrize(
    "seed",
    [42, 123],
)
def test_direct_module_comparison(
    n_classes,
    string_labels,
    seed,
):

    dataset = make_dataset(
        n_classes=n_classes,
        string_labels=string_labels,
    )

    result = run_experiment(
        dataset,
        seeds=(seed,),
    )

    for run in result.runs:

        splitter = (
            split_random_row
            if run.strategy == "stratified_random_row"
            else split_group_separated
        )

        split = splitter(
            dataset,
            random_state=seed,
            test_size=0.30,
        )

        trained = train_model(
            dataset,
            split,
            model_name=run.model_name,
        )

        evaluated = evaluate_predictions(
            trained
        )

        assert run.train_indices == split.train_indices
        assert run.test_indices == split.test_indices

        assert run.evaluation == evaluated

        assert (
            run.model_parameters
            == trained.model_parameters
        )

        assert (
            run.preprocessing_parameters
            == trained.preprocessing_parameters
        )


def test_repeated_experiment(dataset):

    first = run_experiment(
        dataset,
        seeds=(42, 123),
    )

    second = run_experiment(
        dataset,
        seeds=(42, 123),
    )

    assert first.config == second.config

    for a, b in zip(
        first.runs,
        second.runs,
        strict=True,
    ):

        assert a.train_indices == b.train_indices
        assert a.test_indices == b.test_indices
        assert a.evaluation == b.evaluation

        assert (
            a.model_parameters
            == b.model_parameters
        )

        assert (
            a.preprocessing_parameters
            == b.preprocessing_parameters
        )


# ==================================================
# Error propagation
# ==================================================


@pytest.mark.parametrize(
    "stage,attribute,error_type,expected",
    [
        (
            "Splitting",
            "split_random_row",
            SplitError,
            "strategy=stratified_random_row",
        ),
        (
            "Splitting",
            "split_group_separated",
            SplitError,
            "strategy=group_separated",
        ),
        (
            "Training",
            "train_model",
            TrainingError,
            "model=logistic_regression",
        ),
        (
            "Evaluation",
            "evaluate_predictions",
            EvaluationError,
            "model=logistic_regression",
        ),
    ],
)
def test_contextual_errors(
    dataset,
    monkeypatch,
    stage,
    attribute,
    error_type,
    expected,
):

    original_error = error_type(
        "Simulated failure"
    )

    def fail(*args, **kwargs):

        raise original_error

    monkeypatch.setattr(
        experiments,
        attribute,
        fail,
    )

    with pytest.raises(
        ExperimentError
    ) as captured:

        run_experiment(
            dataset,
            seeds=(42,),
        )

    message = str(captured.value)

    assert f"{stage} failed" in message
    assert "seed=42" in message
    assert expected in message
    assert "Simulated failure" in message

    assert (
        captured.value.__cause__
        is original_error
    )


def test_unexpected_error_not_hidden(
    dataset,
    monkeypatch,
):

    def fail(*args, **kwargs):

        raise RuntimeError(
            "Unexpected programming error"
        )

    monkeypatch.setattr(
        experiments,
        "train_model",
        fail,
    )

    with pytest.raises(
        RuntimeError,
        match="Unexpected programming error",
    ):

        run_experiment(
            dataset,
            seeds=(42,),
        )


def test_experiment_stops_after_failure(
    dataset,
    monkeypatch,
):

    calls = []

    def training_spy(
        dataset,
        split,
        *,
        model_name,
    ):

        calls.append(model_name)

        if len(calls) == 2:

            raise TrainingError(
                "Second model failed"
            )

        return train_model(
            dataset,
            split,
            model_name=model_name,
        )

    monkeypatch.setattr(
        experiments,
        "train_model",
        training_spy,
    )

    with pytest.raises(
        ExperimentError,
        match="Second model failed",
    ):

        run_experiment(
            dataset,
            seeds=(42, 123),
        )

    assert calls == [
        "logistic_regression",
        "knn",
    ]


# ==================================================
# Inconsistent intermediate results
# ==================================================


@pytest.mark.parametrize(
    "field,value",
    [
        ("strategy", "unknown"),
        ("random_state", 999),
    ],
)
def test_inconsistent_split_metadata(
    dataset,
    monkeypatch,
    field,
    value,
):

    def invalid_split(*args, **kwargs):

        split = split_random_row(
            *args,
            **kwargs,
        )

        return replace(
            split,
            **{field: value},
        )

    monkeypatch.setattr(
        experiments,
        "split_random_row",
        invalid_split,
    )

    with pytest.raises(
        ExperimentError,
        match="Inconsistent split metadata",
    ):

        run_experiment(
            dataset,
            seeds=(42,),
        )


def test_unexpected_group_overlap(
    dataset,
    monkeypatch,
):

    def invalid_split(*args, **kwargs):

        split = split_group_separated(
            *args,
            **kwargs,
        )

        return replace(
            split,
            overlapping_groups=1,
        )

    monkeypatch.setattr(
        experiments,
        "split_group_separated",
        invalid_split,
    )

    with pytest.raises(
        ExperimentError,
        match="Unexpected group overlap",
    ):

        run_experiment(
            dataset,
            seeds=(42,),
        )


def test_unexpected_row_overlap(
    dataset,
    monkeypatch,
):

    def invalid_split(*args, **kwargs):

        split = split_random_row(
            *args,
            **kwargs,
        )

        return replace(
            split,
            test_indices=(
                split.train_indices[0],
                *split.test_indices[1:],
            ),
        )

    monkeypatch.setattr(
        experiments,
        "split_random_row",
        invalid_split,
    )

    with pytest.raises(
        ExperimentError,
        match="Unexpected row overlap",
    ):

        run_experiment(
            dataset,
            seeds=(42,),
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_name", "unknown"),
        ("strategy", "unknown"),
        ("random_state", 999),
        ("train_samples", 999),
        ("test_samples", 999),
        ("test_indices", ()),
    ],
)
def test_inconsistent_training_metadata(
    dataset,
    monkeypatch,
    field,
    value,
):

    def invalid_training(*args, **kwargs):

        trained = train_model(
            *args,
            **kwargs,
        )

        return replace(
            trained,
            **{field: value},
        )

    monkeypatch.setattr(
        experiments,
        "train_model",
        invalid_training,
    )

    with pytest.raises(
        ExperimentError,
        match="Inconsistent training metadata",
    ):

        run_experiment(
            dataset,
            seeds=(42,),
        )


def test_testing_label_alignment(
    dataset,
    monkeypatch,
):

    def invalid_training(*args, **kwargs):

        trained = train_model(
            *args,
            **kwargs,
        )

        labels = list(trained.y_true)

        labels[0] = (
            int(labels[0]) + 1
        ) % 3

        return replace(
            trained,
            y_true=tuple(labels),
        )

    monkeypatch.setattr(
        experiments,
        "train_model",
        invalid_training,
    )

    with pytest.raises(
        ExperimentError,
        match="Testing label alignment failed",
    ):

        run_experiment(
            dataset,
            seeds=(42,),
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_name", "unknown"),
        ("strategy", "unknown"),
        ("random_state", 999),
        ("train_samples", 999),
        ("test_samples", 999),
        ("training_warnings", ("Unexpected",)),
        ("converged", False),
    ],
)
def test_inconsistent_evaluation_metadata(
    dataset,
    monkeypatch,
    field,
    value,
):

    def invalid_evaluation(*args, **kwargs):

        evaluated = evaluate_predictions(
            *args,
            **kwargs,
        )

        return replace(
            evaluated,
            **{field: value},
        )

    monkeypatch.setattr(
        experiments,
        "evaluate_predictions",
        invalid_evaluation,
    )

    with pytest.raises(
        ExperimentError,
        match="Inconsistent evaluation metadata",
    ):

        run_experiment(
            dataset,
            seeds=(42,),
        )


# ==================================================
# Input protection and serialization
# ==================================================


def test_input_protection(dataset):

    X = dataset.X.copy(deep=True)
    y = dataset.y.copy(deep=True)
    groups = dataset.groups.copy(deep=True)

    models = ["knn", "logistic_regression"]
    seeds = [123, 42]

    result = run_experiment(
        dataset,
        models=models,
        seeds=seeds,
    )

    pd.testing.assert_frame_equal(
        dataset.X,
        X,
    )

    pd.testing.assert_series_equal(
        dataset.y,
        y,
    )

    pd.testing.assert_series_equal(
        dataset.groups,
        groups,
    )

    assert models == [
        "knn",
        "logistic_regression",
    ]

    assert seeds == [123, 42]

    models.clear()
    seeds.clear()

    assert result.config.models == (
        "knn",
        "logistic_regression",
    )

    assert result.config.seeds == (123, 42)


def test_parameter_dictionary_independence(
    dataset,
    monkeypatch,
):

    observed = []

    def training_spy(*args, **kwargs):

        trained = train_model(
            *args,
            **kwargs,
        )

        observed.append(trained)

        return trained

    monkeypatch.setattr(
        experiments,
        "train_model",
        training_spy,
    )

    result = run_experiment(
        dataset,
        seeds=(42,),
    )

    for trained, run in zip(
        observed,
        result.runs,
        strict=True,
    ):

        assert (
            trained.model_parameters
            is not run.model_parameters
        )

        assert (
            trained.preprocessing_parameters
            is not run.preprocessing_parameters
        )

        trained.model_parameters[
            "test_marker"
        ] = True

        assert (
            "test_marker"
            not in run.model_parameters
        )


def test_json_serialization(result):

    payload = result.to_dict()

    restored = json.loads(
        json.dumps(
            payload,
            allow_nan=False,
        )
    )

    assert restored == payload

    assert len(restored["runs"]) == 8


def test_serialized_dictionary_independence(result):

    payload = result.to_dict()

    payload["config"]["models"].clear()

    payload["runs"][0]["train_indices"].clear()

    payload["runs"][0]["model_parameters"].clear()

    payload["runs"][0]["evaluation"][
        "class_recall"
    ].clear()

    assert result.config.models

    assert result.runs[0].train_indices

    assert result.runs[0].model_parameters

    assert result.runs[0].evaluation.class_recall


@pytest.mark.parametrize(
    "object_name,field,value",
    [
        ("result", "n_splits", 999),
        ("config", "test_size", 0.90),
        ("run", "model_name", "unknown"),
    ],
)
def test_frozen_result_objects(
    result,
    object_name,
    field,
    value,
):

    objects = {
        "result": result,
        "config": result.config,
        "run": result.runs[0],
    }

    with pytest.raises(FrozenInstanceError):

        setattr(
            objects[object_name],
            field,
            value,
        )


def test_runtime_measurements(result):

    assert np.isfinite(result.runtime_seconds)
    assert result.runtime_seconds >= 0

    for run in result.runs:

        for duration in (
            run.fit_seconds,
            run.predict_seconds,
            run.evaluation_seconds,
        ):

            assert np.isfinite(duration)
            assert duration >= 0


def test_training_warning_preservation(
    dataset,
    monkeypatch,
):

    def training_spy(*args, **kwargs):

        trained = train_model(
            *args,
            **kwargs,
        )

        return replace(
            trained,
            training_warnings=(
                "ConvergenceWarning: simulated",
            ),
            converged=False,
        )

    monkeypatch.setattr(
        experiments,
        "train_model",
        training_spy,
    )

    result = run_experiment(
        dataset,
        models=("logistic_regression",),
        seeds=(42,),
    )

    for run in result.runs:

        assert run.evaluation.training_warnings == (
            "ConvergenceWarning: simulated",
        )

        assert run.evaluation.converged is False


def test_knn_convergence_status(dataset):

    result = run_experiment(
        dataset,
        models=("knn",),
        seeds=(42,),
    )

    assert all(
        run.evaluation.converged is None
        for run in result.runs
    )
