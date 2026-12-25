"""Comprehensive split-sensitivity tests."""

import json
import math
import random

from dataclasses import replace, FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from sklearn.datasets import make_classification

import modeltrust.experiments as experiments

from modeltrust.validation import validate_dataset
from modeltrust.experiments import run_experiment

from modeltrust.sensitivity import (
    SIGN_TOLERANCE,
    METRICS,
    SensitivityError,
    SensitivityResult,
    analyze_sensitivity,
)


@pytest.fixture(scope="module")
def experiment():

    X, y = make_classification(
        n_samples=240,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        n_classes=3,
        random_state=42,
    )

    frame = pd.DataFrame(
        X,
        columns=[
            f"feature_{i + 1}"
            for i in range(6)
        ],
    )

    frame["target"] = y

    frame["group"] = np.repeat(
        np.arange(40),
        6,
    )

    dataset = validate_dataset(
        frame,
        target="target",
        group="group",
        objective="unseen_groups",
    )

    return run_experiment(
        dataset,
        seeds=(42, 123, 202, 340, 512),
    )


def modify_run(experiment, **changes):

    run = replace(
        experiment.runs[0],
        **changes,
    )

    return replace(
        experiment,
        runs=(run, *experiment.runs[1:]),
    )


def modify_evaluation(experiment, **changes):

    evaluation = replace(
        experiment.runs[0].evaluation,
        **changes,
    )

    return modify_run(
        experiment,
        evaluation=evaluation,
    )


def controlled_metrics(
    experiment,
    gaps,
    metric="balanced_accuracy",
):

    seeds = experiment.config.seeds[:len(gaps)]

    model = "logistic_regression"

    gap_by_seed = dict(zip(seeds, gaps))

    runs = []

    for run in experiment.runs:

        if (
            run.model_name != model
            or run.random_state not in seeds
        ):
            continue

        gap = gap_by_seed[run.random_state]

        if run.strategy == "stratified_random_row":

            value = max(gap, 0.0)

        else:

            value = max(-gap, 0.0)

        evaluation = replace(
            run.evaluation,
            **{metric: value},
        )

        runs.append(
            replace(
                run,
                evaluation=evaluation,
            )
        )

    config = replace(
        experiment.config,
        models=(model,),
        seeds=seeds,
    )

    return replace(
        experiment,
        config=config,
        runs=tuple(runs),
        n_splits=2 * len(seeds),
        n_model_fits=2 * len(seeds),
        n_evaluations=2 * len(seeds),
    )


# ==================================================
# Known statistical examples
# ==================================================


@pytest.mark.parametrize(
    "metric",
    METRICS,
)
@pytest.mark.parametrize(
    "gaps,expected_mean,expected_sd,counts",
    [
        (
            [0.10, 0.06, 0.07, 0.08, 0.04],
            0.07,
            0.02,
            (5, 0, 0),
        ),
        (
            [-0.10, -0.10],
            -0.10,
            0.0,
            (0, 2, 0),
        ),
        (
            [0.0, 0.0, 0.0],
            0.0,
            0.0,
            (0, 0, 3),
        ),
        (
            [0.10, -0.10],
            0.0,
            0.10,
            (1, 1, 0),
        ),
        (
            [0.10, -0.10, 0.0],
            0.0,
            math.sqrt(0.02 / 3),
            (1, 1, 1),
        ),
        (
            [0.25],
            0.25,
            0.0,
            (1, 0, 0),
        ),
        (
            [-0.25],
            -0.25,
            0.0,
            (0, 1, 0),
        ),
        (
            [0.0],
            0.0,
            0.0,
            (0, 0, 1),
        ),
        (
            [1.0, -1.0],
            0.0,
            1.0,
            (1, 1, 0),
        ),
    ],
)
def test_known_statistics(
    experiment,
    metric,
    gaps,
    expected_mean,
    expected_sd,
    counts,
):

    controlled = controlled_metrics(
        experiment,
        gaps,
        metric,
    )

    result = analyze_sensitivity(controlled)

    model = result.model_results[0]

    summary = getattr(model, metric)

    assert summary.n_pairs == len(gaps)

    assert summary.mean_gap == pytest.approx(
        expected_mean,
        abs=1e-15,
    )

    assert summary.gap_sd == pytest.approx(
        expected_sd,
        abs=1e-15,
    )

    assert summary.min_gap == min(gaps)
    assert summary.max_gap == max(gaps)

    assert (
        summary.positive_gap_count,
        summary.negative_gap_count,
        summary.zero_gap_count,
    ) == counts

    actual_gaps = [
        getattr(pair, f"{metric}_gap")
        for pair in model.comparisons
    ]

    assert actual_gaps == gaps

    assert summary.mean_gap_pp == pytest.approx(
        expected_mean * 100
    )

    assert summary.gap_sd_pp == pytest.approx(
        expected_sd * 100
    )

    assert summary.min_gap_pp == min(gaps) * 100
    assert summary.max_gap_pp == max(gaps) * 100


@pytest.mark.parametrize(
    "gap,expected",
    [
        (0.0, (0, 0, 1)),
        (1e-14, (0, 0, 1)),
        (-1e-14, (0, 0, 1)),
        (1e-12, (0, 0, 1)),
        (-1e-12, (0, 0, 1)),
        (1.01e-12, (1, 0, 0)),
        (-1.01e-12, (0, 1, 0)),
    ],
)
def test_sign_tolerance(
    experiment,
    gap,
    expected,
):

    controlled = controlled_metrics(
        experiment,
        [gap],
    )

    result = analyze_sensitivity(controlled)

    summary = (
        result.model_results[0]
        .balanced_accuracy
    )

    assert SIGN_TOLERANCE == 1e-12

    assert (
        summary.positive_gap_count,
        summary.negative_gap_count,
        summary.zero_gap_count,
    ) == expected

    # Preserve the original gap even when
    # classified as numerically zero.

    assert summary.mean_gap == gap


def test_metrics_independent(experiment):

    controlled = controlled_metrics(
        experiment,
        [0.10, -0.10],
        "accuracy",
    )

    result = analyze_sensitivity(controlled)

    model = result.model_results[0]

    assert model.accuracy.mean_gap == 0.0

    assert model.accuracy.gap_sd == pytest.approx(
        0.10
    )

    original = analyze_sensitivity(experiment)

    expected = (
        original.model_results[0]
        .comparisons[:2]
    )

    assert [
        pair.balanced_accuracy_gap
        for pair in model.comparisons
    ] == [
        pair.balanced_accuracy_gap
        for pair in expected
    ]


# ==================================================
# Independent statistical verification
# ==================================================


@pytest.mark.parametrize(
    "seed",
    [42, 123, 202, 340, 512],
)
@pytest.mark.parametrize(
    "metric",
    METRICS,
)
def test_randomized_statistics(
    experiment,
    seed,
    metric,
):

    rng = np.random.default_rng(seed)

    gaps = rng.uniform(
        -1,
        1,
        size=5,
    ).tolist()

    controlled = controlled_metrics(
        experiment,
        gaps,
        metric,
    )

    result = analyze_sensitivity(controlled)

    summary = getattr(
        result.model_results[0],
        metric,
    )

    np.testing.assert_allclose(
        summary.mean_gap,
        np.mean(gaps),
        rtol=1e-12,
        atol=1e-12,
    )

    np.testing.assert_allclose(
        summary.gap_sd,
        np.std(gaps, ddof=0),
        rtol=1e-12,
        atol=1e-12,
    )

    assert summary.positive_gap_count == sum(
        gap > SIGN_TOLERANCE
        for gap in gaps
    )

    assert summary.negative_gap_count == sum(
        gap < -SIGN_TOLERANCE
        for gap in gaps
    )


# ==================================================
# Pairing and ordering
# ==================================================


def test_result_metadata(experiment):

    result = analyze_sensitivity(experiment)

    assert isinstance(result, SensitivityResult)

    assert result.n_samples == 240
    assert result.n_features == 6
    assert result.n_classes == 3
    assert result.n_groups == 40

    assert result.n_pairs == 10

    assert result.models == experiment.config.models
    assert result.seeds == experiment.config.seeds

    assert result.objective == "unseen_groups"

    assert result.requested_test_size == 0.30
    assert result.n_candidates == 100

    assert result.standard_deviation_ddof == 0


@pytest.mark.parametrize(
    "seed",
    [42, 123, 202],
)
def test_shuffled_runs(experiment, seed):

    runs = list(experiment.runs)

    random.Random(seed).shuffle(runs)

    shuffled = replace(
        experiment,
        runs=tuple(runs),
    )

    assert (
        analyze_sensitivity(shuffled)
        == analyze_sensitivity(experiment)
    )


def test_configured_order(experiment):

    config = replace(
        experiment.config,
        models=tuple(
            reversed(experiment.config.models)
        ),
        seeds=tuple(
            reversed(experiment.config.seeds)
        ),
    )

    reordered = replace(
        experiment,
        config=config,
    )

    result = analyze_sensitivity(reordered)

    assert tuple(
        model.model_name
        for model in result.model_results
    ) == config.models

    for model in result.model_results:

        assert tuple(
            pair.random_state
            for pair in model.comparisons
        ) == config.seeds


def test_pair_values(experiment):

    result = analyze_sensitivity(experiment)

    indexed = {
        (
            run.model_name,
            run.random_state,
            run.strategy,
        ): run
        for run in experiment.runs
    }

    for model in result.model_results:

        for pair in model.comparisons:

            random_run = indexed[
                (
                    model.model_name,
                    pair.random_state,
                    "stratified_random_row",
                )
            ]

            group_run = indexed[
                (
                    model.model_name,
                    pair.random_state,
                    "group_separated",
                )
            ]

            for metric in METRICS:

                random_value = getattr(
                    random_run.evaluation,
                    metric,
                )

                group_value = getattr(
                    group_run.evaluation,
                    metric,
                )

                assert getattr(
                    pair,
                    f"random_row_{metric}",
                ) == random_value

                assert getattr(
                    pair,
                    f"group_separated_{metric}",
                ) == group_value

                assert getattr(
                    pair,
                    f"{metric}_gap",
                ) == random_value - group_value

            assert (
                pair.random_row_test_samples
                == random_run.test_samples
            )

            assert (
                pair.group_separated_test_samples
                == group_run.test_samples
            )

            assert (
                pair.random_row_overlapping_groups
                == random_run.overlapping_groups
            )

            assert (
                pair.group_separated_overlapping_groups
                == 0
            )


# ==================================================
# Invalid experiment and configuration
# ==================================================


@pytest.mark.parametrize(
    "invalid",
    [None, {}, [], 123, "experiment"],
)
def test_invalid_experiment_type(invalid):

    with pytest.raises(SensitivityError):

        analyze_sensitivity(invalid)


@pytest.mark.parametrize(
    "field,value",
    [
        ("objective", "unseen_rows"),
        ("config", None),
        ("n_samples", 0),
        ("n_samples", True),
        ("n_samples", 240.0),
        ("n_features", 0),
        ("n_classes", 1),
        ("n_classes", 241),
        ("n_groups", 1),
        ("n_groups", 241),
        ("n_splits", 999),
        ("n_model_fits", 999),
        ("n_evaluations", 999),
        ("runs", []),
        ("runs", ()),
    ],
)
def test_invalid_experiment_metadata(
    experiment,
    field,
    value,
):

    invalid = replace(
        experiment,
        **{field: value},
    )

    with pytest.raises(SensitivityError):

        analyze_sensitivity(invalid)


@pytest.mark.parametrize(
    "field,value",
    [
        ("models", ()),
        ("models", ["knn"]),
        ("models", ("unknown",)),
        ("models", (123,)),
        ("models", ("knn", "knn")),
        ("seeds", ()),
        ("seeds", [42]),
        ("seeds", (True,)),
        ("seeds", (np.bool_(False),)),
        ("seeds", (-1,)),
        ("seeds", (2**32,)),
        ("seeds", (42.0,)),
        ("seeds", (42, 42)),
        ("strategies", ()),
        ("strategies", ("unknown",)),
        ("test_size", 0),
        ("test_size", 1),
        ("test_size", True),
        ("test_size", float("nan")),
        ("test_size", float("inf")),
        ("test_size", "0.3"),
        ("n_candidates", 0),
        ("n_candidates", 10001),
        ("n_candidates", True),
        ("n_candidates", 100.0),
    ],
)
def test_invalid_configuration(
    experiment,
    field,
    value,
):

    config = replace(
        experiment.config,
        **{field: value},
    )

    invalid = replace(
        experiment,
        config=config,
    )

    with pytest.raises(SensitivityError):

        analyze_sensitivity(invalid)


def test_missing_run(experiment):

    invalid = replace(
        experiment,
        runs=experiment.runs[:-1],
    )

    with pytest.raises(SensitivityError):

        analyze_sensitivity(invalid)


def test_duplicate_run(experiment):

    invalid = replace(
        experiment,
        runs=(
            experiment.runs[0],
            *experiment.runs[:-1],
        ),
    )

    with pytest.raises(
        SensitivityError,
        match="Duplicate experiment run",
    ):

        analyze_sensitivity(invalid)


def test_invalid_run_type(experiment):

    invalid = replace(
        experiment,
        runs=(
            None,
            *experiment.runs[1:],
        ),
    )

    with pytest.raises(SensitivityError):

        analyze_sensitivity(invalid)


# ==================================================
# Invalid run and evaluation metadata
# ==================================================


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_name", "unknown"),
        ("strategy", "unknown"),
        ("random_state", 999),
        ("random_state", True),
        ("train_samples", 0),
        ("test_samples", 0),
        ("train_samples", 999),
        ("test_samples", True),
        ("train_groups", 0),
        ("test_groups", 0),
        ("train_groups", 41),
        ("test_groups", 41),
        ("overlapping_groups", -1),
        ("overlapping_groups", 41),
        ("test_group_overlap_fraction", -0.1),
        ("test_group_overlap_fraction", 1.1),
        ("test_group_overlap_fraction", float("nan")),
        ("test_group_overlap_fraction", 0.0),
        ("requested_test_size", 0.90),
        ("actual_test_size", 0.90),
        ("train_indices", []),
        ("test_indices", ()),
        ("evaluation", None),
    ],
)
def test_invalid_run_metadata(
    experiment,
    field,
    value,
):

    invalid = modify_run(
        experiment,
        **{field: value},
    )

    with pytest.raises(SensitivityError):

        analyze_sensitivity(invalid)


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_name", "unknown"),
        ("strategy", "unknown"),
        ("random_state", 999),
        ("random_state", True),
        ("train_samples", 999),
        ("test_samples", 999),
        ("test_samples", True),
    ],
)
def test_inconsistent_evaluation(
    experiment,
    field,
    value,
):

    invalid = modify_evaluation(
        experiment,
        **{field: value},
    )

    with pytest.raises(SensitivityError):

        analyze_sensitivity(invalid)


@pytest.mark.parametrize(
    "metric",
    METRICS,
)
@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        np.bool_(False),
        "0.5",
        -0.01,
        1.01,
        float("nan"),
        float("inf"),
        float("-inf"),
        complex(0.5, 0),
    ],
)
def test_invalid_metrics(
    experiment,
    metric,
    value,
):

    invalid = modify_evaluation(
        experiment,
        **{metric: value},
    )

    with pytest.raises(SensitivityError):

        analyze_sensitivity(invalid)


# ==================================================
# Partition integrity
# ==================================================


@pytest.mark.parametrize(
    "index",
    [-1, 240, True, 1.0, "1"],
)
def test_invalid_row_index(
    experiment,
    index,
):

    original = experiment.runs[0]

    invalid = modify_run(
        experiment,
        train_indices=(
            index,
            *original.train_indices[1:],
        ),
    )

    with pytest.raises(SensitivityError):

        analyze_sensitivity(invalid)


def test_duplicate_row_index(experiment):

    original = experiment.runs[0]

    invalid = modify_run(
        experiment,
        train_indices=(
            original.train_indices[1],
            *original.train_indices[1:],
        ),
    )

    with pytest.raises(
        SensitivityError,
        match="Duplicate row index",
    ):

        analyze_sensitivity(invalid)


def test_row_overlap(experiment):

    original = experiment.runs[0]

    invalid = modify_run(
        experiment,
        test_indices=(
            original.train_indices[0],
            *original.test_indices[1:],
        ),
    )

    with pytest.raises(
        SensitivityError,
        match="Row overlap",
    ):

        analyze_sensitivity(invalid)


def test_inconsistent_group_counts(experiment):

    original = experiment.runs[0]

    invalid = modify_run(
        experiment,
        overlapping_groups=(
            original.overlapping_groups - 1
        ),
    )

    with pytest.raises(SensitivityError):

        analyze_sensitivity(invalid)


def test_group_separated_overlap(experiment):

    runs = list(experiment.runs)

    index = next(
        i for i, run in enumerate(runs)
        if run.strategy == "group_separated"
    )

    run = runs[index]

    runs[index] = replace(
        run,
        train_groups=run.train_groups + 1,
        overlapping_groups=1,
        test_group_overlap_fraction=(
            1 / run.test_groups
        ),
    )

    invalid = replace(
        experiment,
        runs=tuple(runs),
    )

    with pytest.raises(
        SensitivityError,
        match="Group-separated overlap",
    ):

        analyze_sensitivity(invalid)


def test_inconsistent_partitions(experiment):

    original = experiment.runs[0]

    invalid = modify_run(
        experiment,
        train_indices=tuple(
            reversed(original.train_indices)
        ),
    )

    with pytest.raises(
        SensitivityError,
        match="Inconsistent partitions across models",
    ):

        analyze_sensitivity(invalid)


# ==================================================
# No computation and input protection
# ==================================================


def test_no_additional_training(
    experiment,
    monkeypatch,
):

    def forbidden(*args, **kwargs):

        pytest.fail(
            "Unexpected ML computation"
        )

    for name in (
        "train_model",
        "evaluate_predictions",
        "split_random_row",
        "split_group_separated",
        "run_experiment",
    ):

        monkeypatch.setattr(
            experiments,
            name,
            forbidden,
        )

    result = analyze_sensitivity(experiment)

    assert result.n_pairs == 10


def test_input_protection(experiment):

    before = experiment.to_dict()

    analyze_sensitivity(experiment)

    assert experiment.to_dict() == before


def test_repeatability(experiment):

    assert (
        analyze_sensitivity(experiment)
        == analyze_sensitivity(experiment)
    )


def test_json_serialization(experiment):

    result = analyze_sensitivity(experiment)

    payload = result.to_dict()

    restored = json.loads(
        json.dumps(
            payload,
            allow_nan=False,
        )
    )

    assert restored == payload

    assert len(payload["model_results"]) == 2

    serialized = json.dumps(payload)

    assert '"train_indices"' not in serialized
    assert '"test_indices"' not in serialized


def test_serialization_independence(experiment):

    result = analyze_sensitivity(experiment)

    before = result.to_dict()

    payload = result.to_dict()

    payload["models"].clear()
    payload["seeds"].clear()

    payload["model_results"][0][
        "comparisons"
    ].clear()

    payload["model_results"][0][
        "accuracy"
    ].clear()

    assert result.to_dict() == before


@pytest.mark.parametrize(
    "object_name,field,value",
    [
        ("result", "n_pairs", 999),
        ("model", "model_name", "unknown"),
        ("pair", "random_state", 999),
        ("metric", "mean_gap", 0.99),
    ],
)
def test_frozen_results(
    experiment,
    object_name,
    field,
    value,
):

    result = analyze_sensitivity(experiment)

    model = result.model_results[0]

    objects = {
        "result": result,
        "model": model,
        "pair": model.comparisons[0],
        "metric": model.balanced_accuracy,
    }

    with pytest.raises(FrozenInstanceError):

        setattr(
            objects[object_name],
            field,
            value,
        )


def test_percentage_point_serialization(
    experiment,
):

    result = analyze_sensitivity(experiment)

    for model in result.model_results:

        for pair in model.comparisons:

            payload = pair.to_dict()

            assert payload["accuracy_gap_pp"] == (
                pair.accuracy_gap * 100
            )

            assert payload[
                "balanced_accuracy_gap_pp"
            ] == pair.balanced_accuracy_gap * 100

        for metric in METRICS:

            summary = getattr(model, metric)

            payload = summary.to_dict()

            for field in (
                "mean_gap",
                "gap_sd",
                "min_gap",
                "max_gap",
            ):

                assert payload[f"{field}_pp"] == (
                    payload[field] * 100
                )
