"""Public deployment-aware evaluation API."""

import json
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .validation import validate_dataset
from .training import SUPPORTED_MODELS
from .experiments import DEFAULT_SEEDS, run_experiment
from .matched_experiments import run_matched_experiment
from .uncertainty import analyze_uncertainty
from .recommendations import generate_recommendations
from .reporting.schema import ReportDocument, build_report
from .reporting.html_report import render_html, write_html_report
from .reporting.json_report import render_json, write_json_report


class EvaluationAPIError(ValueError):
    """Public evaluation failure."""


@dataclass(frozen=True)
class EvaluationReport:
    """User-facing evaluation report."""

    document: ReportDocument

    def to_dict(self):
        return json.loads(self.to_json())

    def to_html(self):
        return render_html(self.document)

    def to_json(self):
        return render_json(self.document)

    def save(self, path):
        if not isinstance(path, (str, Path)):
            raise EvaluationAPIError(
                "Output path must be a string or Path."
            )

        if isinstance(path, str) and not path.strip():
            raise EvaluationAPIError(
                "Output path cannot be empty."
            )

        destination = Path(path)
        suffix = destination.suffix.lower()

        if suffix == ".html":
            write_html_report(self.document, destination)

        elif suffix == ".json":
            write_json_report(self.document, destination)

        else:
            raise EvaluationAPIError(
                "Supported output extensions: .html and .json."
            )

        return destination


def _require(condition, message):
    if not condition:
        raise EvaluationAPIError(message)


def _integer(value, name, minimum, maximum):
    _require(
        isinstance(value, Integral)
        and not isinstance(value, (bool, np.bool_)),
        f"{name} must be an integer.",
    )

    value = int(value)

    _require(
        minimum <= value <= maximum,
        f"{name} must be between {minimum} and {maximum}.",
    )

    return value


def _fraction(value, name):
    _require(
        isinstance(value, Real)
        and not isinstance(value, (bool, np.bool_)),
        f"{name} must be numeric.",
    )

    value = float(value)

    _require(
        isfinite(value) and 0 < value < 1,
        f"{name} must be strictly between 0 and 1.",
    )

    return value


def _sequence(value, name):
    _require(
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes)),
        f"{name} must be a sequence.",
    )

    _require(
        len(value) > 0,
        f"{name} cannot be empty.",
    )

    return tuple(value)


def _stage(name, function, *args, **kwargs):
    try:
        return function(*args, **kwargs)

    except Exception as exc:
        raise EvaluationAPIError(
            f"{name} failed: {exc}"
        ) from exc


def evaluate(
    data,
    *,
    target,
    group,
    objective,
    exclude=None,
    dataset_name=None,
    models=SUPPORTED_MODELS,
    seeds=DEFAULT_SEEDS,
    test_size=0.30,
    n_candidates=100,
    fixed_test_fraction=0.50,
    n_bootstrap=2000,
    confidence_level=0.95,
    bootstrap_seed=42,
):
    """Evaluate classification reliability for unseen groups."""

    _require(
        isinstance(data, (pd.DataFrame, str, Path)),
        "data must be a DataFrame or CSV path.",
    )

    for name, value in (
        ("target", target),
        ("group", group),
    ):
        _require(
            isinstance(value, str) and bool(value.strip()),
            f"{name} must be a non-empty string.",
        )

    _require(
        target != group,
        "Target and group columns must be different.",
    )

    _require(
        isinstance(objective, str)
        and objective == "unseen_groups",
        "Supported objective: unseen_groups.",
    )

    if exclude is not None:
        _require(
            isinstance(exclude, Sequence)
            and not isinstance(exclude, (str, bytes)),
            "exclude must be a sequence of column names.",
        )

        exclude = tuple(exclude)

        _require(
            all(
                isinstance(column, str)
                and bool(column.strip())
                for column in exclude
            ),
            "Excluded columns must be non-empty strings.",
        )

        _require(
            len(set(exclude)) == len(exclude),
            "Excluded columns must be unique.",
        )

        _require(
            target not in exclude and group not in exclude,
            "Target and group cannot be explicitly excluded.",
        )

    if dataset_name is None:
        if isinstance(data, pd.DataFrame):
            dataset_name = "DataFrame dataset"
        else:
            dataset_name = Path(data).stem

    _require(
        isinstance(dataset_name, str)
        and bool(dataset_name.strip()),
        "dataset_name must be a non-empty string.",
    )

    dataset_name = dataset_name.strip()

    models = _sequence(models, "models")

    _require(
        all(
            isinstance(model, str)
            and model in SUPPORTED_MODELS
            for model in models
        ),
        f"Supported models: {SUPPORTED_MODELS}.",
    )

    _require(
        len(set(models)) == len(models),
        "Models must be unique.",
    )

    seeds = _sequence(seeds, "seeds")

    seeds = tuple(
        _integer(seed, "seed", 0, 2**32 - 1)
        for seed in seeds
    )

    _require(
        len(set(seeds)) == len(seeds),
        "Seeds must be unique.",
    )

    test_size = _fraction(test_size, "test_size")

    fixed_test_fraction = _fraction(
        fixed_test_fraction,
        "fixed_test_fraction",
    )

    confidence_level = _fraction(
        confidence_level,
        "confidence_level",
    )

    n_candidates = _integer(
        n_candidates, "n_candidates", 1, 10000
    )

    n_bootstrap = _integer(
        n_bootstrap, "n_bootstrap", 1, 100000
    )

    bootstrap_seed = _integer(
        bootstrap_seed,
        "bootstrap_seed",
        0,
        2**32 - 1,
    )

    dataset = _stage(
        "Dataset validation",
        validate_dataset,
        data,
        target=target,
        group=group,
        objective=objective,
        exclude=exclude,
    )

    experiment = _stage(
        "Regular experiment",
        run_experiment,
        dataset,
        models=models,
        seeds=seeds,
        test_size=test_size,
        n_candidates=n_candidates,
    )

    matched = _stage(
        "Matched experiment",
        run_matched_experiment,
        dataset,
        models=models,
        seeds=seeds,
        test_size=test_size,
        fixed_test_fraction=fixed_test_fraction,
        n_candidates=n_candidates,
    )

    expected_fits = 2 * len(models) * len(seeds)

    _require(
        experiment.n_model_fits == expected_fits,
        "Unexpected regular experiment fit count.",
    )

    _require(
        matched.n_model_fits == expected_fits,
        "Unexpected matched experiment fit count.",
    )

    uncertainty = _stage(
        "Group bootstrap uncertainty",
        analyze_uncertainty,
        matched,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        bootstrap_seed=bootstrap_seed,
    )

    recommendation = _stage(
        "Deployment recommendations",
        generate_recommendations,
        dataset,
        experiment=experiment,
        matched=matched,
        uncertainty=uncertainty,
        provenance_confirmed=True,
    )

    document = _stage(
        "Report construction",
        build_report,
        recommendation,
        dataset_name=dataset_name,
    )

    return EvaluationReport(document=document)
