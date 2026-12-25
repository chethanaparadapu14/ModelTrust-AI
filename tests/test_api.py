"""Tests for the public ModelTrust evaluation API."""

import json
from dataclasses import FrozenInstanceError
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import modeltrust
import modeltrust.api as api

from modeltrust import (
    evaluate,
    EvaluationReport,
    EvaluationAPIError,
)


def make_dataset():
    rng = np.random.default_rng(42)

    groups = np.repeat(np.arange(60), 6)
    labels = np.tile([0, 1, 0, 1, 0, 1], 60)

    X = rng.normal(size=(360, 6))
    X[:, 0] += labels * 1.5
    X[:, 1] += labels * 0.8

    frame = pd.DataFrame(
        X,
        columns=[f"feature_{i}" for i in range(6)],
    )

    frame["target"] = labels
    frame["group_id"] = groups

    return frame


def configuration(**updates):
    options = {
        "target": "target",
        "group": "group_id",
        "objective": "unseen_groups",
        "dataset_name": "API Test Dataset",
        "models": ["logistic_regression", "knn"],
        "seeds": [42, 123],
        "n_bootstrap": 2000,
    }

    options.update(updates)

    return options


STAGES = (
    ("validate_dataset", "Dataset validation"),
    ("run_experiment", "Regular experiment"),
    ("run_matched_experiment", "Matched experiment"),
    ("analyze_uncertainty", "Group bootstrap uncertainty"),
    ("generate_recommendations", "Deployment recommendations"),
    ("build_report", "Report construction"),
)


@pytest.fixture(scope="module")
def verified_evaluation():
    frame = make_dataset()
    original = frame.copy(deep=True)

    calls = []
    outputs = {}
    inputs = {}

    def instrument(name, function):
        def wrapped(*args, **kwargs):
            calls.append(name)
            inputs[name] = (args, kwargs)
            result = function(*args, **kwargs)
            outputs[name] = result
            return result

        return wrapped

    with ExitStack() as stack:
        for name, _ in STAGES:
            stack.enter_context(
                patch.object(
                    api,
                    name,
                    instrument(name, getattr(api, name)),
                )
            )

        report = evaluate(frame, **configuration())

    pd.testing.assert_frame_equal(frame, original)

    return {
        "report": report,
        "calls": calls,
        "outputs": outputs,
        "inputs": inputs,
    }


@pytest.fixture(scope="module")
def report(verified_evaluation):
    return verified_evaluation["report"]


def test_public_exports():
    assert modeltrust.evaluate is evaluate
    assert modeltrust.EvaluationReport is EvaluationReport
    assert modeltrust.EvaluationAPIError is EvaluationAPIError


def test_public_return_type(report):
    assert isinstance(report, EvaluationReport)


def test_report_is_frozen(report):
    with pytest.raises(FrozenInstanceError):
        report.document = None


def test_execution_order(verified_evaluation):
    expected = [name for name, _ in STAGES]

    assert verified_evaluation["calls"] == expected


def test_model_fit_budget(verified_evaluation):
    outputs = verified_evaluation["outputs"]

    regular = outputs["run_experiment"]
    matched = outputs["run_matched_experiment"]

    assert regular.n_model_fits == 8
    assert matched.n_model_fits == 8

    assert (
        regular.n_model_fits + matched.n_model_fits
    ) == 16


def test_common_dataset_provenance(verified_evaluation):
    dataset = verified_evaluation["outputs"][
        "validate_dataset"
    ]

    inputs = verified_evaluation["inputs"]

    assert inputs["run_experiment"][0][0] is dataset

    assert (
        inputs["run_matched_experiment"][0][0]
        is dataset
    )

    assert (
        inputs["generate_recommendations"][0][0]
        is dataset
    )

    assert (
        inputs["generate_recommendations"][1][
            "provenance_confirmed"
        ]
        is True
    )


def test_group_and_target_not_features(verified_evaluation):
    dataset = verified_evaluation["outputs"][
        "validate_dataset"
    ]

    assert "target" not in dataset.X.columns
    assert "group_id" not in dataset.X.columns
    assert dataset.X.shape == (360, 6)


def test_uncertainty_uses_matched_evidence(
    verified_evaluation,
):
    inputs = verified_evaluation["inputs"]
    outputs = verified_evaluation["outputs"]

    assert (
        inputs["analyze_uncertainty"][0][0]
        is outputs["run_matched_experiment"]
    )


def test_dictionary_serialization(report):
    payload = report.to_dict()

    assert isinstance(payload, dict)
    assert payload == json.loads(report.to_json())


def test_strict_json_compatibility(report):
    payload = report.to_dict()

    assert json.loads(
        json.dumps(payload, allow_nan=False)
    ) == payload


def test_html_serialization(report):
    html = report.to_html()

    assert isinstance(html, str)
    assert "<html" in html.lower()
    assert "API Test Dataset" in html


def test_deterministic_rendering(report):
    assert report.to_dict() == report.to_dict()
    assert report.to_json() == report.to_json()
    assert report.to_html() == report.to_html()


def test_dictionary_is_independent(report):
    first = report.to_dict()
    first["temporary_test_key"] = True

    assert "temporary_test_key" not in report.to_dict()


def test_json_export(report, tmp_path):
    path = tmp_path / "report.json"

    assert report.save(path) == path

    assert json.loads(
        path.read_text(encoding="utf-8")
    ) == report.to_dict()


def test_html_export(report, tmp_path):
    path = tmp_path / "report.html"

    assert report.save(str(path)) == path

    assert path.read_text(
        encoding="utf-8"
    ) == report.to_html()


@pytest.mark.parametrize(
    "extension",
    [".pdf", ".csv", ".txt", ""],
)
def test_unsupported_export_extension(
    report, tmp_path, extension,
):
    path = tmp_path / f"report{extension}"

    with pytest.raises(
        EvaluationAPIError,
        match="Supported output extensions",
    ):
        report.save(path)

    assert not path.exists()


@pytest.mark.parametrize("path", [None, 123, [], "", "   "])
def test_invalid_export_path(report, path):
    with pytest.raises(EvaluationAPIError):
        report.save(path)


@pytest.mark.parametrize("extension", [".html", ".json"])
def test_existing_report_protection(
    report, tmp_path, extension,
):
    path = tmp_path / f"existing{extension}"
    original = b"Important existing file"

    path.write_bytes(original)

    with pytest.raises((FileExistsError, ValueError)):
        report.save(path)

    assert path.read_bytes() == original


def test_export_without_training(report, tmp_path):
    with (
        patch.object(api, "run_experiment") as regular,
        patch.object(api, "run_matched_experiment") as matched,
        patch.object(api, "analyze_uncertainty") as uncertainty,
    ):
        report.to_dict()
        report.to_json()
        report.to_html()

        report.save(tmp_path / "report.json")
        report.save(tmp_path / "report.html")

        regular.assert_not_called()
        matched.assert_not_called()
        uncertainty.assert_not_called()


@pytest.mark.parametrize(
    "updates",
    [
        {"target": ""},
        {"target": None},
        {"group": ""},
        {"group": 123},
        {"group": "target"},
        {"objective": "regression"},
        {"objective": "temporal"},
        {"objective": None},
        {"dataset_name": ""},
        {"dataset_name": "   "},
        {"dataset_name": 123},
        {"exclude": "feature_0"},
        {"exclude": [None]},
        {"exclude": [""]},
        {"exclude": ["feature_0", "feature_0"]},
        {"exclude": ["target"]},
        {"exclude": ["group_id"]},
        {"models": []},
        {"models": "knn"},
        {"models": ["unsupported_model"]},
        {"models": ["knn", "knn"]},
        {"models": [None]},
        {"seeds": []},
        {"seeds": "42"},
        {"seeds": [42, 42]},
        {"seeds": [-1]},
        {"seeds": [True]},
        {"seeds": [np.bool_(True)]},
        {"seeds": [1.5]},
        {"seeds": [2**32]},
        {"test_size": 0},
        {"test_size": 1},
        {"test_size": -0.1},
        {"test_size": float("nan")},
        {"test_size": float("inf")},
        {"test_size": True},
        {"test_size": "0.3"},
        {"fixed_test_fraction": 0},
        {"fixed_test_fraction": 1},
        {"confidence_level": 0},
        {"confidence_level": 1},
        {"confidence_level": float("nan")},
        {"n_candidates": 0},
        {"n_candidates": 10001},
        {"n_candidates": True},
        {"n_candidates": 1.5},
        {"n_bootstrap": 0},
        {"n_bootstrap": 100001},
        {"n_bootstrap": False},
        {"bootstrap_seed": -1},
        {"bootstrap_seed": 2**32},
        {"bootstrap_seed": True},
    ],
)
def test_invalid_configuration_rejected_before_training(
    updates,
):
    with (
        patch.object(api, "validate_dataset") as validation,
        patch.object(api, "run_experiment") as regular,
        patch.object(api, "run_matched_experiment") as matched,
    ):
        with pytest.raises(EvaluationAPIError):
            evaluate(
                make_dataset(),
                **configuration(**updates),
            )

        validation.assert_not_called()
        regular.assert_not_called()
        matched.assert_not_called()


@pytest.mark.parametrize("data", [None, 123, [], {}])
def test_invalid_input_type(data):
    with pytest.raises(
        EvaluationAPIError,
        match="data must be a DataFrame or CSV path",
    ):
        evaluate(data, **configuration())


@pytest.mark.parametrize(
    "column",
    ["target", "group_id"],
)
def test_missing_required_columns(column):
    frame = make_dataset().drop(columns=[column])

    with patch.object(api, "run_experiment") as regular:

        with pytest.raises(
            EvaluationAPIError,
            match="Dataset validation failed",
        ) as error:
            evaluate(frame, **configuration())

        assert error.value.__cause__ is not None
        regular.assert_not_called()


def test_nonexistent_csv(tmp_path):
    path = tmp_path / "missing.csv"

    with pytest.raises(
        EvaluationAPIError,
        match="Dataset validation failed",
    ):
        evaluate(path, **configuration())


def test_csv_input_and_protection(tmp_path):
    frame = make_dataset()
    path = tmp_path / "synthetic_dataset.csv"

    frame.to_csv(path, index=False)
    original = path.read_bytes()

    result = evaluate(
        path,
        **configuration(dataset_name=None),
    )

    assert isinstance(result, EvaluationReport)
    assert "synthetic_dataset" in result.to_html()
    assert path.read_bytes() == original


def test_dataframe_input_protection():
    frame = make_dataset()
    original = frame.copy(deep=True)

    result = evaluate(
        frame,
        **configuration(dataset_name=None),
    )

    pd.testing.assert_frame_equal(frame, original)

    assert "DataFrame dataset" in result.to_html()


@pytest.mark.parametrize("failed_stage, stage_label", STAGES)
def test_contextual_stage_errors(
    monkeypatch,
    failed_stage,
    stage_label,
):
    failure = RuntimeError("Synthetic stage failure")
    calls = []

    def fake_stage(name):
        def execute(*args, **kwargs):
            calls.append(name)

            if name == failed_stage:
                raise failure

            return SimpleNamespace(n_model_fits=8)

        return execute

    for name, _ in STAGES:
        monkeypatch.setattr(
            api,
            name,
            fake_stage(name),
        )

    with pytest.raises(EvaluationAPIError) as error:
        evaluate(make_dataset(), **configuration())

    assert stage_label in str(error.value)
    assert error.value.__cause__ is failure
    assert calls[-1] == failed_stage


@pytest.mark.parametrize(
    "invalid_stage",
    ["run_experiment", "run_matched_experiment"],
)
def test_unexpected_fit_count(monkeypatch, invalid_stage):
    monkeypatch.setattr(
        api,
        "validate_dataset",
        lambda *args, **kwargs: object(),
    )

    for name in ("run_experiment", "run_matched_experiment"):
        count = 7 if name == invalid_stage else 8

        monkeypatch.setattr(
            api,
            name,
            lambda *args, count=count, **kwargs:
                SimpleNamespace(n_model_fits=count),
        )

    with patch.object(api, "analyze_uncertainty") as uncertainty:

        with pytest.raises(
            EvaluationAPIError,
            match="Unexpected .* fit count",
        ):
            evaluate(make_dataset(), **configuration())

        uncertainty.assert_not_called()


def test_default_training_budget(monkeypatch):
    calls = {}

    def fake_experiment(name):
        def execute(*args, **kwargs):
            calls[name] = kwargs

            fits = (
                2
                * len(kwargs["models"])
                * len(kwargs["seeds"])
            )

            return SimpleNamespace(n_model_fits=fits)

        return execute

    monkeypatch.setattr(
        api,
        "validate_dataset",
        lambda *args, **kwargs: object(),
    )

    for name in ("run_experiment", "run_matched_experiment"):
        monkeypatch.setattr(
            api,
            name,
            fake_experiment(name),
        )

    for name in (
        "analyze_uncertainty",
        "generate_recommendations",
        "build_report",
    ):
        monkeypatch.setattr(
            api,
            name,
            lambda *args, **kwargs: object(),
        )

    result = evaluate(
        make_dataset(),
        target="target",
        group="group_id",
        objective="unseen_groups",
    )

    assert isinstance(result, EvaluationReport)

    for options in calls.values():
        assert options["models"] == (
            "logistic_regression",
            "knn",
        )

        assert options["seeds"] == (
            42, 123, 202, 340, 512
        )

    total_fits = sum(
        2 * len(options["models"]) * len(options["seeds"])
        for options in calls.values()
    )

    assert total_fits == 40


def test_end_to_end_repeatability(report):
    repeated = evaluate(
        make_dataset(),
        **configuration(),
    )

    assert repeated.to_dict() == report.to_dict()
    assert repeated.to_json() == report.to_json()
    assert repeated.to_html() == report.to_html()
