"""Independent statistical tests for paired group bootstrap."""

from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
)

from modeltrust.validation import validate_dataset

from modeltrust.matched_experiments import (
    MatchedConditionResult,
    MatchedComparison,
    run_matched_experiment,
)

from modeltrust.uncertainty import (
    UncertaintyError,
    bootstrap_comparison,
    analyze_uncertainty,
)


def make_pair(y, groups, clean, overlap, seed=42):
    y = tuple(y)
    groups = tuple(groups)

    indices = tuple(range(len(y)))

    def condition(name, predictions):
        return MatchedConditionResult(
            condition=name,
            internal_adapter_strategy=(
                "group_separated"
                if name == "clean"
                else "stratified_random_row"
            ),
            source_indices=indices,
            source_test_indices=indices,
            local_test_indices=indices,
            y_true=y,
            y_pred=tuple(predictions),
            test_groups=groups,
            model_parameters={},
            preprocessing_parameters={},
            evaluation={
                "accuracy": float(
                    accuracy_score(y, predictions)
                ),
                "balanced_accuracy": float(
                    balanced_accuracy_score(y, predictions)
                ),
            },
            fit_seconds=0.0,
            predict_seconds=0.0,
        )

    a = condition("clean", clean)
    b = condition("overlap", overlap)

    return MatchedComparison(
        model_name="knn",
        random_state=seed,
        clean=a,
        overlap=b,
        accuracy_gap_pp=100 * (
            b.accuracy - a.accuracy
        ),
        balanced_accuracy_gap_pp=100 * (
            b.balanced_accuracy - a.balanced_accuracy
        ),
    )


def directional_pair(direction="positive", n_groups=40):
    y = []
    groups = []
    clean = []
    overlap = []

    for group in range(n_groups):
        for label in (0, 1):
            y.append(label)
            groups.append(group)

            clean.append(
                label if group % 4 == 0 else 1 - label
            )

            overlap.append(label)

    if direction == "negative":
        clean, overlap = overlap, clean

    elif direction == "zero":
        overlap = clean.copy()

    return make_pair(
        y,
        groups,
        clean,
        overlap,
    )


def test_known_observed_metrics():
    pair = make_pair(
        y=[0, 0, 1],
        groups=["A", "A", "B"],
        clean=[0, 1, 1],
        overlap=[0, 0, 0],
    )

    accuracy, ba = bootstrap_comparison(pair)

    assert accuracy.observed_gap_pp == pytest.approx(0)
    assert ba.observed_gap_pp == pytest.approx(-25)

    assert accuracy.test_groups == 2
    assert accuracy.test_samples == 3

    assert accuracy.min_group_size == 1
    assert accuracy.max_group_size == 2

    assert accuracy.valid_repetitions == 2000
    assert ba.invalid_repetitions > 0


@pytest.mark.parametrize("confidence", [0.90, 0.95, 0.99])
def test_independent_explicit_resampling(confidence):
    # Unequal group sizes and mixed class composition.
    pair = make_pair(
        y=[0, 0, 1, 0, 1, 1, 1, 0, 1],
        groups=["A", "A", "A", "B", "B", "C", "C", "D", "D"],
        clean=[0, 1, 1, 0, 0, 1, 0, 0, 1],
        overlap=[0, 0, 1, 1, 1, 0, 1, 0, 0],
    )

    estimates = bootstrap_comparison(
        pair,
        n_bootstrap=1000,
        confidence_level=confidence,
        bootstrap_seed=123,
    )

    y = np.array(pair.clean.y_true)
    clean = np.array(pair.clean.y_pred)
    overlap = np.array(pair.overlap.y_pred)
    groups = np.array(pair.clean.test_groups)

    unique_groups = list(dict.fromkeys(groups))

    group_rows = [
        np.flatnonzero(groups == group)
        for group in unique_groups
    ]

    rng = np.random.default_rng(
        np.random.SeedSequence([123, 42])
    )

    acc_gaps = []
    ba_gaps = []

    # Explicit row expansion: independent reference
    # for the optimized aggregate calculations.
    for start in range(0, 1000, 64):
        size = min(64, 1000 - start)

        draws = rng.multinomial(
            4,
            [0.25] * 4,
            size=size,
        )

        for weights in draws:
            sampled_rows = np.concatenate([
                np.tile(indices, weight)
                for indices, weight in zip(
                    group_rows,
                    weights,
                )
            ])

            actual = y[sampled_rows]
            prediction_a = clean[sampled_rows]
            prediction_b = overlap[sampled_rows]

            acc_gaps.append(
                100 * (
                    np.mean(prediction_b == actual)
                    - np.mean(prediction_a == actual)
                )
            )

            if len(np.unique(actual)) == 2:
                recalls = []

                for label in (0, 1):
                    mask = actual == label

                    recalls.append(
                        np.mean(
                            prediction_b[mask] == actual[mask]
                        )
                        - np.mean(
                            prediction_a[mask] == actual[mask]
                        )
                    )

                ba_gaps.append(
                    100 * np.mean(recalls)
                )

    for estimate, gaps in zip(
        estimates,
        (acc_gaps, ba_gaps),
    ):
        assert estimate.valid_repetitions == len(gaps)

        assert estimate.bootstrap_mean_gap_pp == pytest.approx(
            np.mean(gaps)
        )

        assert estimate.bootstrap_sd_pp == pytest.approx(
            np.std(gaps, ddof=0)
        )

        alpha = 1 - confidence

        lower, upper = np.quantile(
            gaps,
            [alpha / 2, 1 - alpha / 2],
        )

        assert estimate.ci_lower_pp == pytest.approx(lower)
        assert estimate.ci_upper_pp == pytest.approx(upper)


@pytest.mark.parametrize(
    "direction,expected",
    [
        ("positive", "positive_conditional_gap"),
        ("negative", "negative_conditional_gap"),
        ("zero", "inconclusive_degenerate_distribution"),
    ],
)
def test_directional_interpretation(direction, expected):
    estimates = bootstrap_comparison(
        directional_pair(direction)
    )

    for estimate in estimates:
        assert estimate.interpretation == expected

        if direction == "positive":
            assert estimate.ci_lower_pp > 0

        elif direction == "negative":
            assert estimate.ci_upper_pp < 0

        else:
            assert estimate.ci_lower_pp == 0
            assert estimate.ci_upper_pp == 0


def test_limited_group_support():
    estimates = bootstrap_comparison(
        directional_pair(n_groups=9)
    )

    for estimate in estimates:
        assert estimate.interpretation == (
            "inconclusive_limited_support"
        )

        assert "limited_test_group_support" in estimate.warnings

        assert estimate.ci_lower_pp is not None


def test_low_bootstrap_repetitions():
    estimates = bootstrap_comparison(
        directional_pair(),
        n_bootstrap=200,
    )

    for estimate in estimates:
        assert estimate.interpretation == (
            "inconclusive_exploratory_only"
        )

        assert "low_bootstrap_repetitions" in estimate.warnings


def test_missing_class_repetitions():
    # The minority class appears in just one group.
    y = [0] * 29 + [1]
    groups = list(range(30))

    pair = make_pair(
        y,
        groups,
        clean=[0] * 30,
        overlap=y,
    )

    accuracy, ba = bootstrap_comparison(pair)

    assert accuracy.valid_repetitions == 2000
    assert accuracy.ci_lower_pp is not None

    assert ba.invalid_repetitions > 100

    assert ba.ci_lower_pp is None
    assert ba.ci_upper_pp is None

    assert ba.interpretation == (
        "inconclusive_insufficient_repetitions"
    )

    assert "missing_class_repetitions" in ba.warnings


def test_bootstrap_reproducibility():
    pair = directional_pair()

    first = bootstrap_comparison(pair)
    second = bootstrap_comparison(pair)

    assert first == second


def test_changed_bootstrap_seed():
    pair = directional_pair()

    first = bootstrap_comparison(
        pair,
        bootstrap_seed=42,
    )

    second = bootstrap_comparison(
        pair,
        bootstrap_seed=123,
    )

    assert first[0].observed_gap_pp == second[0].observed_gap_pp

    assert (
        first[0].bootstrap_mean_gap_pp
        != second[0].bootstrap_mean_gap_pp
    )


def test_equivalent_draws_across_models():
    pair = directional_pair()

    other = replace(
        pair,
        model_name="logistic_regression",
    )

    first = bootstrap_comparison(pair)
    second = bootstrap_comparison(other)

    for a, b in zip(first, second):
        assert a.bootstrap_mean_gap_pp == b.bootstrap_mean_gap_pp
        assert a.bootstrap_sd_pp == b.bootstrap_sd_pp
        assert a.ci_lower_pp == b.ci_lower_pp
        assert a.ci_upper_pp == b.ci_upper_pp


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_bootstrap": 0},
        {"n_bootstrap": 199},
        {"n_bootstrap": 20001},
        {"n_bootstrap": True},
        {"n_bootstrap": 200.5},
        {"confidence_level": 0},
        {"confidence_level": 1},
        {"confidence_level": -0.1},
        {"confidence_level": np.nan},
        {"confidence_level": np.inf},
        {"confidence_level": True},
        {"confidence_level": "0.95"},
        {"bootstrap_seed": -1},
        {"bootstrap_seed": 2**32},
        {"bootstrap_seed": True},
        {"bootstrap_seed": 1.5},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(UncertaintyError):
        bootstrap_comparison(
            directional_pair(),
            **kwargs,
        )


@pytest.mark.parametrize(
    "field",
    [
        "indices",
        "labels",
        "groups",
        "prediction_length",
        "unknown_class",
        "duplicate_index",
        "nonfinite_group",
        "missing_label",
        "wrong_metric",
        "wrong_gap",
        "condition",
    ],
)
def test_invalid_matched_data(field):
    pair = directional_pair()

    clean = pair.clean
    overlap = pair.overlap

    if field == "indices":
        overlap = replace(
            overlap,
            source_test_indices=tuple(
                reversed(overlap.source_test_indices)
            ),
        )

    elif field == "labels":
        overlap = replace(
            overlap,
            y_true=tuple(1 - x for x in overlap.y_true),
        )

    elif field == "groups":
        overlap = replace(
            overlap,
            test_groups=tuple(
                reversed(overlap.test_groups)
            ),
        )

    elif field == "prediction_length":
        clean = replace(
            clean,
            y_pred=clean.y_pred[:-1],
        )

    elif field == "unknown_class":
        clean = replace(
            clean,
            y_pred=(99,) + clean.y_pred[1:],
        )

    elif field == "duplicate_index":
        clean = replace(
            clean,
            source_test_indices=(1,) + clean.source_test_indices[1:],
        )

    elif field == "nonfinite_group":
        clean = replace(
            clean,
            test_groups=(float("nan"),) + clean.test_groups[1:],
        )

    elif field == "missing_label":
        clean = replace(
            clean,
            y_true=(None,) + clean.y_true[1:],
        )

    elif field == "wrong_metric":
        clean = replace(
            clean,
            evaluation={
                **clean.evaluation,
                "accuracy": 0.99,
            },
        )

    elif field == "wrong_gap":
        pair = replace(
            pair,
            accuracy_gap_pp=999.0,
        )

    elif field == "condition":
        clean = replace(
            clean,
            condition="unknown",
        )

    pair = replace(
        pair,
        clean=clean,
        overlap=overlap,
    )

    with pytest.raises(UncertaintyError):
        bootstrap_comparison(pair)


def test_single_group_rejected():
    pair = make_pair(
        y=[0, 1, 0, 1],
        groups=["A"] * 4,
        clean=[0, 1, 1, 0],
        overlap=[0, 1, 0, 1],
    )

    with pytest.raises(
        UncertaintyError,
        match="At least two distinct test groups",
    ):
        bootstrap_comparison(pair)


def test_invalid_object():
    with pytest.raises(UncertaintyError):
        bootstrap_comparison(None)

    with pytest.raises(UncertaintyError):
        analyze_uncertainty(None)


@pytest.fixture(scope="module")
def experiment():
    rng = np.random.default_rng(42)

    rows = []

    for group in range(40):
        for position in range(6):
            rows.append({
                "group": group,
                "x1": rng.normal(),
                "x2": group % 2 + rng.normal(),
                "label": group % 2,
            })

    dataset = validate_dataset(
        pd.DataFrame(rows),
        target="label",
        group="group",
        objective="unseen_groups",
    )

    return run_matched_experiment(
        dataset,
        seeds=(42, 123),
    )


def test_experiment_integration(experiment):
    before = json.dumps(
        experiment.to_dict(),
        allow_nan=False,
    )

    result = analyze_uncertainty(experiment)

    assert result.n_comparisons == 4
    assert result.n_metric_estimates == 8

    assert result.additional_model_fits == 0
    assert result.additional_predictions == 0

    assert before == json.dumps(
        experiment.to_dict(),
        allow_nan=False,
    )

    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize(
    "corruption",
    ["missing", "duplicate", "fit_count", "partition_count"],
)
def test_inconsistent_experiment(experiment, corruption):
    if corruption == "missing":
        modified = replace(
            experiment,
            comparisons=experiment.comparisons[:-1],
        )

    elif corruption == "duplicate":
        modified = replace(
            experiment,
            comparisons=(
                experiment.comparisons
                + (experiment.comparisons[0],)
            ),
        )

    elif corruption == "fit_count":
        modified = replace(
            experiment,
            n_model_fits=999,
        )

    else:
        modified = replace(
            experiment,
            n_partitions=999,
        )

    with pytest.raises(UncertaintyError):
        analyze_uncertainty(modified)


def test_run_order_independence(experiment):
    original = analyze_uncertainty(experiment)

    reordered = replace(
        experiment,
        comparisons=tuple(
            reversed(experiment.comparisons)
        ),
    )

    assert original == analyze_uncertainty(reordered)


def test_global_random_state_unchanged():
    before = np.random.get_state()

    bootstrap_comparison(directional_pair())

    after = np.random.get_state()

    assert before[0] == after[0]

    np.testing.assert_array_equal(
        before[1],
        after[1],
    )

    assert before[2:] == after[2:]
