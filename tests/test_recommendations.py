"""Tests for evidence-based deployment recommendations."""

import json
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import pandas as pd
import pytest

from modeltrust.validation import validate_dataset
from modeltrust.experiments import run_experiment
from modeltrust.matched_experiments import run_matched_experiment
from modeltrust.uncertainty import analyze_uncertainty

from modeltrust.recommendations import (
    generate_recommendations,
    RecommendationResult,
    RecommendationError,
    _regular_findings,
)


def build_dataset():

    rows = []

    for group in range(24):

        for index in range(8):

            rows.append({
                "feature_1": index % 2 + group * 0.01,
                "feature_2": group * 0.1 + index * 0.03,
                "feature_3": group * 8 + index,
                "label": index % 2,
                "group": f"group_{group}",
            })

    return pd.DataFrame(rows)


def validate(frame):

    return validate_dataset(
        frame,
        target="label",
        group="group",
        objective="unseen_groups",
    )


@pytest.fixture(scope="module")
def dataset():
    return validate(build_dataset())


@pytest.fixture(scope="module")
def regular(dataset):

    return run_experiment(
        dataset,
        models=("logistic_regression", "knn"),
        seeds=(42, 123),
        test_size=0.3,
        n_candidates=100,
    )


@pytest.fixture(scope="module")
def matched(dataset):

    return run_matched_experiment(
        dataset,
        models=("logistic_regression", "knn"),
        seeds=(42, 123),
        test_size=0.3,
        fixed_test_fraction=0.5,
        n_candidates=100,
    )


@pytest.fixture(scope="module")
def uncertainty(matched):
    return analyze_uncertainty(matched)


def evidence(finding):

    return {
        item.name: item.value
        for item in finding.evidence
    }


def findings(result, rule):

    return [
        item for item in result.findings
        if item.rule_id == rule
    ]


def test_dataset_only(dataset):

    result = generate_recommendations(dataset)

    assert isinstance(result, RecommendationResult)
    assert result.objective == "unseen_groups"
    assert result.recommended_protocol == "group_separated"
    assert len(result.missing_evidence) == 3

    assert findings(result, "PROTOCOL_001")
    assert findings(result, "DATASET_001")
    assert findings(result, "DISTRIBUTION_001")
    assert findings(result, "COVERAGE_002")

    assert result.additional_model_fits == 0
    assert result.additional_predictions == 0
    assert result.additional_bootstrap_draws == 0


@pytest.mark.parametrize("rule", [
    "MISSING_001",
    "MISSING_002",
    "MISSING_003",
])
def test_missing_evidence(dataset, rule):

    result = generate_recommendations(dataset)

    finding = findings(result, rule)[0]

    assert finding.level == "review"
    assert evidence(finding)["evidence_available"] is False


@pytest.mark.parametrize("objective", [
    "known_groups",
    "future_prediction",
    "unknown",
    "",
])
def test_unsupported_objective(dataset, objective):

    invalid = replace(dataset, objective=objective)

    with pytest.raises(RecommendationError):
        generate_recommendations(invalid)


@pytest.mark.parametrize("value", [
    None, {}, [], 42, "dataset",
])
def test_invalid_dataset(value):

    with pytest.raises(RecommendationError):
        generate_recommendations(value)


@pytest.mark.parametrize("value", [
    1, 0, "yes", None,
])
def test_invalid_provenance_value(dataset, value):

    with pytest.raises(RecommendationError):
        generate_recommendations(
            dataset,
            provenance_confirmed=value,
        )


@pytest.mark.parametrize("argument", [
    "experiment",
    "matched",
    "uncertainty",
])
def test_invalid_evidence_types(dataset, argument):

    with pytest.raises(RecommendationError):

        generate_recommendations(
            dataset,
            **{argument: {}},
        )


def test_matched_requires_regular(dataset, matched):

    with pytest.raises(RecommendationError):
        generate_recommendations(
            dataset,
            matched=matched,
        )


def test_uncertainty_requires_matched(dataset, uncertainty):

    with pytest.raises(RecommendationError):
        generate_recommendations(
            dataset,
            uncertainty=uncertainty,
        )


def test_duplicate_findings():

    frame = build_dataset()

    repeated = frame.iloc[[0]].copy()

    cross_group = repeated.copy()
    cross_group["group"] = "group_1"

    conflicting = repeated.copy()
    conflicting["label"] = 1

    frame = pd.concat(
        [frame, repeated, cross_group, conflicting],
        ignore_index=True,
    )

    result = generate_recommendations(validate(frame))

    for rule in (
        "DUPLICATE_001",
        "DUPLICATE_002",
        "DUPLICATE_003",
        "DUPLICATE_004",
    ):
        assert findings(result, rule)

    assert findings(
        result, "DUPLICATE_004"
    )[0].level == "warning"


def test_constant_feature():

    frame = build_dataset()
    frame["constant"] = 1.0

    result = generate_recommendations(validate(frame))

    assert findings(result, "DATASET_002")


def test_insufficient_group_coverage():

    frame = build_dataset()

    frame["label"] = 0
    frame.loc[frame["group"] == "group_0", "label"] = 1

    result = generate_recommendations(validate(frame))

    finding = findings(result, "COVERAGE_001")[0]

    assert finding.level == "warning"

    assert evidence(finding)["min_groups_per_class"] == 1


def test_regular_integration(dataset, regular):

    result = generate_recommendations(
        dataset,
        experiment=regular,
    )

    assert len(findings(result, "SENSITIVITY_001")) == 4

    assert len(findings(result, "RANKING_001")) == 2

    assert evidence(
        findings(result, "OVERLAP_001")[0]
    )["seeds_with_overlap"] > 0

    assert "regular_experiment" in result.available_evidence

    assert "matched_experiment" in result.missing_evidence


@pytest.mark.parametrize("confirmed", [False, True])
def test_provenance(dataset, regular, confirmed):

    result = generate_recommendations(
        dataset,
        experiment=regular,
        provenance_confirmed=confirmed,
    )

    finding = findings(result, "PROVENANCE_001")[0]

    assert finding.level == (
        "information" if confirmed else "warning"
    )

    assert evidence(finding)["caller_confirmed"] == confirmed

    assert evidence(finding)[
        "cryptographic_identity_verified"
    ] is False


@pytest.mark.parametrize("field", [
    "n_samples",
    "n_features",
    "n_classes",
    "n_groups",
])
def test_regular_dataset_dimensions(dataset, regular, field):

    bad = replace(
        regular,
        **{field: getattr(regular, field) + 1},
    )

    with pytest.raises(RecommendationError):

        generate_recommendations(
            dataset,
            experiment=bad,
        )


def test_regular_objective_mismatch(dataset, regular):

    bad = replace(regular, objective="different")

    with pytest.raises(RecommendationError):
        generate_recommendations(
            dataset,
            experiment=bad,
        )


def test_missing_regular_run(dataset, regular):

    bad = replace(regular, runs=regular.runs[:-1])

    with pytest.raises(RecommendationError):
        generate_recommendations(
            dataset,
            experiment=bad,
        )


def test_matched_integration(dataset, regular, matched):

    result = generate_recommendations(
        dataset,
        experiment=regular,
        matched=matched,
        provenance_confirmed=True,
    )

    assert len(findings(result, "MATCHED_001")) == 4

    assert len(findings(result, "RANKING_001")) == 4

    assert result.missing_evidence == (
        "conditional_uncertainty",
    )


def test_matched_config_mismatch(dataset, regular, matched):

    bad = replace(
        matched,
        config=replace(
            matched.config,
            seeds=(999,),
        ),
    )

    with pytest.raises(RecommendationError):

        generate_recommendations(
            dataset,
            experiment=regular,
            matched=bad,
        )


def test_matched_summary_mismatch(dataset, regular, matched):

    original = matched.summaries[0]

    bad_summary = replace(
        original,
        mean_gap_pp=original.mean_gap_pp + 1,
    )

    bad = replace(
        matched,
        summaries=(bad_summary,) + matched.summaries[1:],
    )

    with pytest.raises(RecommendationError):

        generate_recommendations(
            dataset,
            experiment=regular,
            matched=bad,
        )


def test_full_integration(
    dataset, regular, matched, uncertainty,
):

    result = generate_recommendations(
        dataset,
        experiment=regular,
        matched=matched,
        uncertainty=uncertainty,
        provenance_confirmed=True,
    )

    assert not result.missing_evidence

    assert len(
        findings(result, "UNCERTAINTY_001")
    ) == len(uncertainty.estimates)

    assert len(findings(result, "RANKING_001")) == 4

    assert result.additional_model_fits == 0
    assert result.additional_predictions == 0
    assert result.additional_bootstrap_draws == 0

    for item in findings(result, "UNCERTAINTY_001"):

        status = evidence(item)["interpretation"]

        if status.startswith("inconclusive"):
            assert item.level == "review"


@pytest.mark.parametrize("field", [
    "observed_clean",
    "observed_overlap",
    "observed_gap_pp",
    "test_samples",
    "test_groups",
])
def test_uncertainty_evidence_mismatch(
    dataset, regular, matched, uncertainty, field,
):

    original = uncertainty.estimates[0]

    invalid = replace(
        original,
        **{field: getattr(original, field) + 1},
    )

    bad = replace(
        uncertainty,
        estimates=(invalid,) + uncertainty.estimates[1:],
    )

    with pytest.raises(RecommendationError):

        generate_recommendations(
            dataset,
            experiment=regular,
            matched=matched,
            uncertainty=bad,
        )


def test_missing_uncertainty_estimate(
    dataset, regular, matched, uncertainty,
):

    bad = replace(
        uncertainty,
        estimates=uncertainty.estimates[:-1],
    )

    with pytest.raises(RecommendationError):

        generate_recommendations(
            dataset,
            experiment=regular,
            matched=matched,
            uncertainty=bad,
        )


@pytest.mark.parametrize("gap", [0.15, -0.15, 0.0])
def test_signed_sensitivity(gap):

    scores = SimpleNamespace(
        mean_random_row=0.7 + gap,
        mean_group_separated=0.7,
        n_pairs=1,
        positive_gap_count=int(gap > 0),
        negative_gap_count=int(gap < 0),
        zero_gap_count=int(gap == 0),
    )

    sensitivity = SimpleNamespace(
        model_results=(
            SimpleNamespace(
                model_name="test_model",
                accuracy=scores,
                balanced_accuracy=scores,
            ),
        ),
    )

    experiment = SimpleNamespace(
        config=SimpleNamespace(
            models=("test_model",),
        ),
        runs=(
            SimpleNamespace(
                model_name="test_model",
                strategy="stratified_random_row",
                overlapping_groups=1,
            ),
        ),
    )

    result = _regular_findings(experiment, sensitivity)

    items = [
        f for f in result
        if f.rule_id == "SENSITIVITY_001"
    ]

    assert len(items) == 2

    for item in items:

        assert evidence(item)["mean_gap_pp"] == (
            pytest.approx(gap * 100)
        )


def test_reproducibility_and_protection(
    dataset, regular, matched, uncertainty,
):

    before_X = dataset.X.copy(deep=True)
    before_y = dataset.y.copy(deep=True)
    before_groups = dataset.groups.copy(deep=True)

    inputs = (regular, matched, uncertainty)

    before = [
        json.dumps(
            item.to_dict(),
            sort_keys=True,
        )
        for item in inputs
    ]

    kwargs = {
        "experiment": regular,
        "matched": matched,
        "uncertainty": uncertainty,
        "provenance_confirmed": True,
    }

    first = generate_recommendations(dataset, **kwargs)
    second = generate_recommendations(dataset, **kwargs)

    assert first == second

    json.dumps(first.to_dict(), allow_nan=False)

    pd.testing.assert_frame_equal(dataset.X, before_X)
    pd.testing.assert_series_equal(dataset.y, before_y)
    pd.testing.assert_series_equal(
        dataset.groups,
        before_groups,
    )

    after = [
        json.dumps(
            item.to_dict(),
            sort_keys=True,
        )
        for item in inputs
    ]

    assert before == after


def test_immutable_result(dataset):

    result = generate_recommendations(dataset)

    with pytest.raises(FrozenInstanceError):
        result.objective = "changed"

    with pytest.raises(FrozenInstanceError):
        result.findings[0].level = "changed"
