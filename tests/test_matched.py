"""Automated verification of controlled matched evaluation."""

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest

from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

from modeltrust.validation import validate_dataset

from modeltrust.matched import (
    MatchedEvaluationError,
    build_matched_partition,
    _verify_partition,
)

from modeltrust.matched_experiments import (
    run_matched_experiment,
    _summarize,
)


def make_dataset(kind="binary"):
    rng = np.random.default_rng(42)
    rows = []

    for group in range(40):
        signal = rng.normal()

        size = (
            1 if kind == "singleton"
            else 3 + group % 5 if kind == "unequal"
            else 6
        )

        for position in range(size):
            if kind == "mixed":
                label = position % 3
            elif kind == "multiclass":
                label = group % 4
            elif kind == "string":
                label = "A" if group % 2 else "B"
            else:
                label = group % 2

            rows.append({
                "group_id": group,
                "x1": signal + rng.normal(0, 0.1),
                "x2": rng.normal(),
                "x3": rng.normal(),
                "label": label,
            })

    return validate_dataset(
        pd.DataFrame(rows),
        target="label",
        group="group_id",
        objective="unseen_groups",
    )


@pytest.mark.parametrize(
    "kind",
    ["binary", "mixed", "multiclass", "string", "unequal"],
)
@pytest.mark.parametrize("seed", [42, 123, 202])
def test_partition_integrity(kind, seed):
    dataset = make_dataset(kind)

    p = build_matched_partition(
        dataset,
        random_state=seed,
    )

    clean = set(p.clean_train_indices)
    overlap = set(p.overlap_train_indices)
    fixed = set(p.fixed_test_indices)

    labels = dataset.y.tolist()
    groups = dataset.groups.tolist()

    universe = set(range(dataset.n_samples))

    assert clean
    assert overlap
    assert fixed

    assert len(clean) == len(overlap)
    assert not clean & fixed
    assert not overlap & fixed

    assert Counter(labels[i] for i in clean) == Counter(
        labels[i] for i in overlap
    )

    fixed_groups = {groups[i] for i in fixed}

    assert not {groups[i] for i in clean} & fixed_groups
    assert {groups[i] for i in overlap} & fixed_groups

    assert p.clean_overlap_groups == 0
    assert p.overlap_overlap_groups > 0

    assert {labels[i] for i in fixed} == set(labels)

    assert set(p.unused_clean_indices) == universe - clean - fixed
    assert set(p.unused_overlap_indices) == universe - overlap - fixed

    assert set(p.removed_clean_indices) == clean - overlap
    assert set(p.introduced_overlap_indices) == overlap - clean

    assert p.replacement_count > 0

    for old, new in zip(
        p.removed_clean_indices,
        p.introduced_overlap_indices,
    ):
        assert labels[old] == labels[new]


@pytest.mark.parametrize("fraction", [0.2, 0.4, 0.5, 0.7, 0.8])
def test_fixed_test_fraction(fraction):
    dataset = make_dataset()

    p = build_matched_partition(
        dataset,
        fixed_test_fraction=fraction,
    )

    assert p.requested_fixed_test_fraction == fraction
    assert 0 < p.actual_fixed_test_fraction < 1

    assert p.actual_fixed_test_fraction == pytest.approx(
        len(p.fixed_test_indices) / len(p.initial_holdout_indices)
    )


@pytest.mark.parametrize("seed", [42, 123, 202, 340, 512])
def test_partition_reproducibility(seed):
    dataset = make_dataset()

    first = build_matched_partition(dataset, random_state=seed)
    second = build_matched_partition(dataset, random_state=seed)

    assert first == second


@pytest.mark.parametrize(
    "fraction",
    [0, 1, -0.1, True, None, "0.5", np.nan, np.inf],
)
def test_invalid_fraction(fraction):
    with pytest.raises(MatchedEvaluationError):
        build_matched_partition(
            make_dataset(),
            fixed_test_fraction=fraction,
        )


@pytest.mark.parametrize(
    "seed",
    [-1, True, 1.5, "42", 2**32],
)
def test_invalid_seed(seed):
    with pytest.raises(MatchedEvaluationError):
        build_matched_partition(
            make_dataset(),
            random_state=seed,
        )


def test_singleton_group_rejection():
    with pytest.raises(MatchedEvaluationError):
        build_matched_partition(
            make_dataset("singleton")
        )


def test_invalid_dataset():
    with pytest.raises(MatchedEvaluationError):
        build_matched_partition(None)


def test_partition_json_serialization():
    p = build_matched_partition(make_dataset())

    result = json.loads(
        json.dumps(p.to_dict(), allow_nan=False)
    )

    assert result["replacement_count"] == p.replacement_count


def test_partition_mutation_detection():
    dataset = make_dataset()
    p = build_matched_partition(dataset)

    corrupted = replace(
        p,
        fixed_test_indices=p.clean_train_indices,
    )

    with pytest.raises(MatchedEvaluationError):
        _verify_partition(
            corrupted,
            dataset.y.tolist(),
            dataset.groups.tolist(),
        )


@pytest.mark.parametrize(
    "kind",
    ["binary", "mixed", "multiclass", "string", "unequal"],
)
def test_complete_experiment(kind):
    dataset = make_dataset(kind)

    result = run_matched_experiment(
        dataset,
        seeds=(42, 123),
    )

    assert result.n_partitions == 2
    assert result.n_model_fits == 8
    assert result.n_evaluations == 8

    assert len(result.comparisons) == 4
    assert len(result.summaries) == 4

    partitions = {
        p.random_state: p for p in result.partitions
    }

    for pair in result.comparisons:
        partition = partitions[pair.random_state]

        assert pair.clean.source_test_indices == partition.fixed_test_indices
        assert pair.overlap.source_test_indices == partition.fixed_test_indices

        assert pair.clean.y_true == pair.overlap.y_true
        assert pair.clean.test_groups == pair.overlap.test_groups

        assert pair.clean.model_parameters == pair.overlap.model_parameters

        assert (
            pair.clean.preprocessing_parameters
            == pair.overlap.preprocessing_parameters
        )

        for condition in (pair.clean, pair.overlap):
            assert condition.accuracy == pytest.approx(
                accuracy_score(condition.y_true, condition.y_pred)
            )

            assert condition.balanced_accuracy == pytest.approx(
                balanced_accuracy_score(
                    condition.y_true,
                    condition.y_pred,
                )
            )

            assert tuple(
                condition.source_indices[index]
                for index in condition.local_test_indices
            ) == partition.fixed_test_indices

        assert pair.accuracy_gap_pp == pytest.approx(
            (pair.overlap.accuracy - pair.clean.accuracy) * 100
        )

        assert pair.balanced_accuracy_gap_pp == pytest.approx(
            (
                pair.overlap.balanced_accuracy
                - pair.clean.balanced_accuracy
            ) * 100
        )

    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"models": []},
        {"models": "knn"},
        {"models": ["unknown"]},
        {"models": ["knn", "knn"]},
        {"seeds": []},
        {"seeds": [42, 42]},
        {"seeds": [True]},
        {"seeds": [-1]},
        {"seeds": [2**32]},
        {"test_size": 0},
        {"test_size": 1},
        {"test_size": np.nan},
        {"fixed_test_fraction": 0},
        {"fixed_test_fraction": 1},
        {"n_candidates": 0},
        {"n_candidates": 10001},
    ],
)
def test_invalid_experiment_configuration(kwargs, monkeypatch):
    def forbidden_training(*args, **kwargs):
        pytest.fail("Invalid configuration reached model training.")

    monkeypatch.setattr(
        "modeltrust.matched_experiments.train_model",
        forbidden_training,
    )

    with pytest.raises(MatchedEvaluationError):
        run_matched_experiment(
            make_dataset(),
            **kwargs,
        )


@pytest.mark.parametrize("model", ["knn", "logistic_regression"])
def test_reproducible_predictions(model):
    dataset = make_dataset()

    first = run_matched_experiment(
        dataset,
        models=(model,),
        seeds=(42, 123),
    )

    second = run_matched_experiment(
        dataset,
        models=(model,),
        seeds=(42, 123),
    )

    assert first.partitions == second.partitions

    for a, b in zip(first.comparisons, second.comparisons):
        assert a.clean.y_pred == b.clean.y_pred
        assert a.overlap.y_pred == b.overlap.y_pred

        assert a.accuracy_gap_pp == b.accuracy_gap_pp

        assert (
            a.balanced_accuracy_gap_pp
            == b.balanced_accuracy_gap_pp
        )


def test_independent_knn_reference():
    dataset = make_dataset()

    result = run_matched_experiment(
        dataset,
        models=("knn",),
        seeds=(42,),
    )

    p = result.partitions[0]
    pair = result.comparisons[0]

    for indices, condition in (
        (p.clean_train_indices, pair.clean),
        (p.overlap_train_indices, pair.overlap),
    ):
        X_train = dataset.X.iloc[list(indices)]
        y_train = dataset.y.iloc[list(indices)]

        X_test = dataset.X.iloc[list(p.fixed_test_indices)]

        scaler = StandardScaler()

        scaled_train = scaler.fit_transform(X_train)
        scaled_test = scaler.transform(X_test)

        model = KNeighborsClassifier(
            n_neighbors=5,
            metric="euclidean",
            weights="uniform",
            n_jobs=1,
        )

        model.fit(scaled_train, y_train)

        np.testing.assert_array_equal(
            model.predict(scaled_test),
            condition.y_pred,
        )


def test_original_dataset_unchanged():
    dataset = make_dataset()

    X = dataset.X.copy(deep=True)
    y = dataset.y.copy(deep=True)
    groups = dataset.groups.copy(deep=True)

    run_matched_experiment(dataset, seeds=(42,))

    pd.testing.assert_frame_equal(dataset.X, X)
    pd.testing.assert_series_equal(dataset.y, y)
    pd.testing.assert_series_equal(dataset.groups, groups)


def test_known_gap_summary():
    pairs = []

    for clean, overlap in (
        (0.70, 0.80),
        (0.80, 0.75),
        (0.60, 0.60),
    ):
        pairs.append(
            SimpleNamespace(
                model_name="knn",
                clean=SimpleNamespace(
                    accuracy=clean,
                    balanced_accuracy=clean,
                ),
                overlap=SimpleNamespace(
                    accuracy=overlap,
                    balanced_accuracy=overlap,
                ),
            )
        )

    summaries = _summarize(pairs, ("knn",))

    for summary in summaries:
        assert summary.mean_gap_pp == pytest.approx(5 / 3)

        assert summary.gap_sd_pp == pytest.approx(
            np.std([10, -5, 0], ddof=0)
        )

        assert summary.min_gap_pp == pytest.approx(-5)
        assert summary.max_gap_pp == pytest.approx(10)

        assert summary.positive_gap_count == 1
        assert summary.negative_gap_count == 1
        assert summary.zero_gap_count == 1


def test_single_seed_standard_deviation():
    result = run_matched_experiment(
        make_dataset(),
        models=("knn",),
        seeds=(42,),
    )

    for summary in result.summaries:
        assert summary.n_seeds == 1
        assert summary.gap_sd_pp == 0


def test_experiment_failure_context(monkeypatch):
    def failing_training(*args, **kwargs):
        raise RuntimeError("Injected training failure")

    monkeypatch.setattr(
        "modeltrust.matched_experiments.train_model",
        failing_training,
    )

    with pytest.raises(
        MatchedEvaluationError,
        match="Seed 42, model knn",
    ):
        run_matched_experiment(
            make_dataset(),
            models=("knn",),
            seeds=(42,),
        )
