"""Tests for descriptive model ranking stability."""

import json
from dataclasses import FrozenInstanceError, replace

import pytest

from modeltrust.evaluation import EvaluationResult

from modeltrust.experiments import (
    ExperimentConfig,
    ExperimentRun,
    ExperimentResult,
)

from modeltrust.matched import MatchedPartition

from modeltrust.matched_experiments import (
    MatchedConfig,
    MatchedConditionResult,
    MatchedComparison,
    MatchedExperimentResult,
)

from modeltrust.ranking import (
    analyze_ranking,
    RankingError,
    RankingResult,
    REGULAR_PROTOCOLS,
    _rank_protocol,
    _compare_rankings,
    _direction,
    _score,
)


MODELS = ("logistic_regression", "knn")
SEEDS = (42, 123)


def evaluation(model, strategy, seed, accuracy, ba):
    return EvaluationResult(
        model_name=model,
        strategy=strategy,
        random_state=seed,
        train_samples=4,
        test_samples=4,
        accuracy=accuracy,
        balanced_accuracy=ba,
        correct_predictions=int(accuracy * 4),
        incorrect_predictions=4 - int(accuracy * 4),
        class_labels=(0, 1),
        class_recall=(1.0, 0.5),
        class_support=(2, 2),
        confusion_matrix=((2, 0), (1, 1)),
        training_warnings=(),
        converged=True,
    )


@pytest.fixture
def regular():

    config = ExperimentConfig(
        models=MODELS,
        seeds=SEEDS,
        strategies=REGULAR_PROTOCOLS,
        test_size=0.5,
        n_candidates=100,
    )

    runs = []

    for seed in SEEDS:
        for strategy in REGULAR_PROTOCOLS:
            for model in MODELS:

                first = strategy == REGULAR_PROTOCOLS[0]
                is_lr = model == MODELS[0]

                if seed == 42:
                    accuracy = 0.75 if first == is_lr else 0.50
                    ba = 0.50 if first == is_lr else 0.75
                else:
                    accuracy = 0.75
                    ba = 0.75

                runs.append(
                    ExperimentRun(
                        model_name=model,
                        strategy=strategy,
                        random_state=seed,
                        requested_test_size=0.5,
                        actual_test_size=0.5,
                        train_samples=4,
                        test_samples=4,
                        train_groups=2,
                        test_groups=2,
                        overlapping_groups=1 if first else 0,
                        test_group_overlap_fraction=0.5 if first else 0,
                        train_indices=(0, 1, 2, 3),
                        test_indices=(4, 5, 6, 7),
                        model_parameters={},
                        preprocessing_parameters={},
                        evaluation=evaluation(
                            model,
                            strategy,
                            seed,
                            accuracy,
                            ba,
                        ),
                        fit_seconds=0.0,
                        predict_seconds=0.0,
                        evaluation_seconds=0.0,
                    )
                )

    return ExperimentResult(
        config=config,
        n_samples=8,
        n_features=2,
        n_classes=2,
        n_groups=4,
        objective="unseen_groups",
        runs=tuple(runs),
        n_splits=4,
        n_model_fits=8,
        n_evaluations=8,
        runtime_seconds=0.0,
    )


@pytest.fixture
def matched():

    partition = MatchedPartition(
        random_state=42,
        n_samples=8,
        requested_test_size=0.5,
        requested_fixed_test_fraction=0.5,
        actual_fixed_test_fraction=0.5,
        initial_holdout_indices=(4, 5, 6, 7),
        fixed_test_indices=(6, 7),
        clean_train_indices=(0, 1, 2, 3),
        overlap_train_indices=(0, 1, 4, 5),
        eligible_replacement_indices=(4, 5),
        removed_clean_indices=(2, 3),
        introduced_overlap_indices=(4, 5),
        unused_clean_indices=(4, 5),
        unused_overlap_indices=(2, 3),
        clean_overlap_groups=0,
        overlap_overlap_groups=1,
        fixed_test_groups=2,
    )

    def condition(name, value):

        train = getattr(
            partition,
            f"{name}_train_indices",
        )

        return MatchedConditionResult(
            condition=name,
            internal_adapter_strategy=(
                "group_separated"
                if name == "clean"
                else "stratified_random_row"
            ),
            source_indices=train + (6, 7),
            source_test_indices=(6, 7),
            local_test_indices=(4, 5),
            y_true=(0, 1),
            y_pred=(0, 1) if value == 1.0 else (0, 0),
            test_groups=(10, 11),
            model_parameters={},
            preprocessing_parameters={},
            evaluation={
                "accuracy": value,
                "balanced_accuracy": value,
            },
            fit_seconds=0.0,
            predict_seconds=0.0,
        )

    comparisons = []

    for index, model in enumerate(MODELS):

        clean = 1.0 if index == 0 else 0.5
        overlap = 0.5 if index == 0 else 1.0

        comparisons.append(
            MatchedComparison(
                model_name=model,
                random_state=42,
                clean=condition("clean", clean),
                overlap=condition("overlap", overlap),
                accuracy_gap_pp=(overlap - clean) * 100,
                balanced_accuracy_gap_pp=(overlap - clean) * 100,
            )
        )

    return MatchedExperimentResult(
        config=MatchedConfig(
            models=MODELS,
            seeds=(42,),
            test_size=0.5,
            fixed_test_fraction=0.5,
            n_candidates=100,
        ),
        partitions=(partition,),
        comparisons=tuple(comparisons),
        summaries=(),
        n_partitions=1,
        n_model_fits=4,
        n_evaluations=4,
        runtime_seconds=0.0,
    )


def test_regular_public_api(regular):

    result = analyze_ranking(regular)

    assert isinstance(result, RankingResult)
    assert result.family == "regular"
    assert len(result.seed_rankings) == 4
    assert len(result.summaries) == 2
    assert result.additional_model_fits == 0
    assert result.additional_predictions == 0


def test_regular_metric_independence(regular):

    result = analyze_ranking(regular)

    accuracy = result.seed_rankings[0]
    ba = result.seed_rankings[2]

    assert accuracy.first.top_models == (MODELS[0],)
    assert ba.first.top_models == (MODELS[1],)


@pytest.mark.parametrize("metric_index", [0, 1])
def test_regular_reversal_counts(regular, metric_index):

    summary = analyze_ranking(regular).summaries[metric_index]

    assert summary.pairwise[0].reversal_count == 1
    assert summary.pairwise[0].reversal_fraction == 0.5
    assert summary.pairwise[0].unchanged_count == 1
    assert summary.disjoint_top_sets == 1
    assert summary.unchanged_top_sets == 1


def test_matched_public_api(matched):

    result = analyze_ranking(matched)

    assert result.family == "matched"
    assert result.protocols == ("clean", "overlap")
    assert len(result.seed_rankings) == 2

    for row in result.seed_rankings:
        assert row.first.top_models == (MODELS[0],)
        assert row.second.top_models == (MODELS[1],)
        assert row.top_set_change == "disjoint"
        assert row.pairwise_changes[0].classification == (
            "strict_reversal"
        )


def test_mean_rank_and_frequency(regular):

    summary = analyze_ranking(regular).summaries[0]

    assert summary.first.mean_ranking.top_models == (MODELS[0],)

    frequencies = summary.first.top_frequencies

    assert frequencies[0].top_rank_count == 2
    assert frequencies[0].top_rank_fraction == 1.0
    assert frequencies[1].top_rank_fraction == 0.5


@pytest.mark.parametrize(
    "value",
    [
        -0.01,
        1.01,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        None,
        "0.9",
        [],
    ],
)
def test_invalid_scores(value):

    with pytest.raises(RankingError):
        _score(value, "test")


@pytest.mark.parametrize("value", [0, 0.5, 1])
def test_valid_scores(value):
    assert _score(value, "test") == float(value)


@pytest.mark.parametrize(
    "difference, expected",
    [
        (0.1, "a_ahead"),
        (-0.1, "b_ahead"),
        (0.0, "tie"),
        (1e-13, "tie"),
        (-1e-13, "tie"),
        (2e-12, "a_ahead"),
        (-2e-12, "b_ahead"),
    ],
)
def test_pairwise_direction(difference, expected):
    assert _direction(difference) == expected


@pytest.mark.parametrize("invalid", [None, {}, [], 42, "ranking"])
def test_invalid_result(invalid):

    with pytest.raises(RankingError):
        analyze_ranking(invalid)


@pytest.mark.parametrize(
    "changes",
    [
        {"models": ()},
        {"models": ("a",)},
        {"models": ("a", "a")},
        {"models": ("", "b")},
        {"seeds": ()},
        {"seeds": (42, 42)},
        {"seeds": (-1,)},
        {"seeds": (True,)},
        {"seeds": (2**32,)},
    ],
)
def test_invalid_configuration(regular, changes):

    config = replace(regular.config, **changes)

    with pytest.raises(RankingError):
        analyze_ranking(replace(regular, config=config))


def test_missing_regular_run(regular):

    with pytest.raises(RankingError):
        analyze_ranking(
            replace(regular, runs=regular.runs[:-1])
        )


def test_duplicate_regular_run(regular):

    with pytest.raises(RankingError):
        analyze_ranking(
            replace(
                regular,
                runs=regular.runs + (regular.runs[0],),
            )
        )


def test_unexpected_regular_model(regular):

    bad = replace(regular.runs[0], model_name="unexpected")

    with pytest.raises(RankingError):
        analyze_ranking(
            replace(regular, runs=(bad,) + regular.runs[1:])
        )


def test_regular_partition_mismatch(regular):

    bad = replace(
        regular.runs[0],
        train_indices=(0, 1, 2, 4),
        test_indices=(3, 5, 6, 7),
    )

    with pytest.raises(RankingError):
        analyze_ranking(
            replace(regular, runs=(bad,) + regular.runs[1:])
        )


def test_regular_duplicate_indices(regular):

    bad = replace(
        regular.runs[0],
        train_indices=(0, 0, 2, 3),
    )

    with pytest.raises(RankingError):
        analyze_ranking(
            replace(regular, runs=(bad,) + regular.runs[1:])
        )


def test_evaluation_identity_mismatch(regular):

    original = regular.runs[0]

    bad = replace(
        original,
        evaluation=replace(
            original.evaluation,
            random_state=999,
        ),
    )

    with pytest.raises(RankingError):
        analyze_ranking(
            replace(regular, runs=(bad,) + regular.runs[1:])
        )


def test_missing_matched_pair(matched):

    with pytest.raises(RankingError):
        analyze_ranking(
            replace(
                matched,
                comparisons=matched.comparisons[:-1],
            )
        )


def test_duplicate_matched_pair(matched):

    with pytest.raises(RankingError):
        analyze_ranking(
            replace(
                matched,
                comparisons=(
                    matched.comparisons
                    + (matched.comparisons[0],)
                ),
            )
        )


def test_missing_matched_partition(matched):

    with pytest.raises(RankingError):
        analyze_ranking(
            replace(matched, partitions=())
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"source_test_indices": (5, 7)},
        {"local_test_indices": (5, 4)},
        {"y_true": (1, 0)},
        {"test_groups": (20, 21)},
        {"y_pred": (0,)},
        {"evaluation": {"accuracy": 0.8}},
        {"evaluation": {
            "accuracy": 1.1,
            "balanced_accuracy": 0.5,
        }},
    ],
)
def test_invalid_matched_condition(matched, changes):

    original = matched.comparisons[1]

    bad = replace(
        original,
        clean=replace(original.clean, **changes),
    )

    with pytest.raises(RankingError):
        analyze_ranking(
            replace(
                matched,
                comparisons=(matched.comparisons[0], bad),
            )
        )


def test_competition_ranking():

    result = _rank_protocol(
        "test",
        ("A", "B", "C"),
        {"A": 0.9, "B": 0.9, "C": 0.8},
    )

    assert [r.rank for r in result.rankings] == [1, 1, 3]
    assert result.top_models == ("A", "B")


def test_anchored_near_ties():

    result = _rank_protocol(
        "test",
        ("A", "B", "C"),
        {
            "A": 0.9,
            "B": 0.9 - 0.75e-12,
            "C": 0.9 - 1.5e-12,
        },
    )

    assert [r.rank for r in result.rankings] == [1, 1, 3]


def test_tie_transition():

    models = ("A", "B")

    first = _rank_protocol(
        "first", models, {"A": 0.9, "B": 0.9}
    )

    second = _rank_protocol(
        "second", models, {"A": 0.9, "B": 0.8}
    )

    change, pairs = _compare_rankings(first, second)

    assert change == "partial_change"
    assert pairs[0].classification == "tie_transition"


@pytest.mark.parametrize("fixture", ["regular", "matched"])
def test_reproducibility_and_input_protection(request, fixture):

    source = request.getfixturevalue(fixture)

    before = json.dumps(
        source.to_dict(),
        sort_keys=True,
        allow_nan=False,
    )

    first = analyze_ranking(source)
    second = analyze_ranking(source)

    assert first == second

    json.dumps(first.to_dict(), allow_nan=False)

    after = json.dumps(
        source.to_dict(),
        sort_keys=True,
        allow_nan=False,
    )

    assert before == after


def test_immutable_output(regular):

    result = analyze_ranking(regular)

    with pytest.raises(FrozenInstanceError):
        result.family = "modified"

    with pytest.raises(FrozenInstanceError):
        result.seed_rankings[0].random_state = 999
