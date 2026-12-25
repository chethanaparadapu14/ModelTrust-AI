"""Reproduce ModelTrust's published aggregate benchmarks."""

import argparse
import csv
import io
import json
import math
import platform

from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from prepare_datasets import (
    HAR_HASHES,
    PARKINSONS_HASH,
    EXPECTED_HASH,
    checksum,
    verify_source,
    load_har,
    load_parkinsons,
    load_emg,
)

from modeltrust.validation import validate_dataset
from modeltrust.experiments import run_experiment
from modeltrust.sensitivity import analyze_sensitivity

from modeltrust.matched_experiments import (
    run_matched_experiment,
)

from modeltrust.ranking import analyze_ranking


MODELS = ("logistic_regression", "knn")
SEEDS = (42, 123, 202, 340, 512)
METRICS = ("accuracy", "balanced_accuracy")

TOLERANCE = 1e-10

CONFIG = {
    "models": MODELS,
    "seeds": SEEDS,
    "test_size": 0.30,
    "n_candidates": 100,
}

REFERENCES = {
    "day14_sensitivity_summary.csv": (
        "dataset",
        "model_name",
        "metric_name",
    ),
    "day15_matched_summary.csv": (
        "dataset",
        "model_name",
        "metric_name",
    ),
    "day17_ranking_summary.csv": (
        "dataset",
        "family",
        "metric",
        "model_a",
        "model_b",
    ),
    "day23_emg_benchmark_summary.csv": (
        "family",
        "model",
        "metric",
    ),
}

TEXT_FIELDS = {
    "dataset",
    "model_name",
    "metric_name",
    "family",
    "metric",
    "model",
    "model_a",
    "model_b",
    "first_protocol",
    "second_protocol",
    "first_mean_top",
    "second_mean_top",
}

INTEGER_FIELDS = {
    "n_pairs",
    "n_seeds",
    "positive_gap_count",
    "negative_gap_count",
    "zero_gap_count",
    "strict_reversals",
    "tie_transitions",
    "unchanged_top_sets",
    "partial_top_set_changes",
    "disjoint_top_sets",
}


def require(condition, message):

    if not condition:
        raise ValueError(message)


def evaluate_dataset(frame, target, group):

    dataset = validate_dataset(
        frame,
        target=target,
        group=group,
        objective="unseen_groups",
    )

    regular = run_experiment(
        dataset,
        **CONFIG,
    )

    matched = run_matched_experiment(
        dataset,
        fixed_test_fraction=0.50,
        **CONFIG,
    )

    require(
        regular.n_model_fits == 20,
        "Unexpected regular model fit count.",
    )

    require(
        matched.n_model_fits == 20,
        "Unexpected matched model fit count.",
    )

    for run in regular.runs:

        if run.strategy == "group_separated":

            require(
                run.overlapping_groups == 0,
                "Unexpected group overlap.",
            )

    for comparison in matched.comparisons:

        require(
            comparison.clean.source_test_indices
            == comparison.overlap.source_test_indices,
            "Matched test identities differ.",
        )

        require(
            comparison.clean.y_true
            == comparison.overlap.y_true,
            "Matched test labels differ.",
        )

    sensitivity = analyze_sensitivity(regular)

    rankings = (
        analyze_ranking(regular),
        analyze_ranking(matched),
    )

    for ranking in rankings:

        require(
            ranking.additional_model_fits == 0,
            "Ranking performed additional training.",
        )

        require(
            ranking.additional_predictions == 0,
            "Ranking performed additional predictions.",
        )

    return (
        sensitivity,
        matched,
        rankings,
        regular.n_model_fits + matched.n_model_fits,
    )


def sensitivity_rows(name, result):

    rows = []

    for model in result.model_results:

        for metric_name in METRICS:

            metric = getattr(model, metric_name)

            row = {
                "dataset": name,
                "model_name": model.model_name,
                **asdict(metric),
            }

            for field in (
                "mean_gap",
                "gap_sd",
                "min_gap",
                "max_gap",
            ):
                row[field + "_pp"] = row[field] * 100

            rows.append(row)

    return rows


def matched_rows(name, result):

    return [
        {
            "dataset": name,
            **asdict(summary),
        }
        for summary in result.summaries
    ]


def ranking_rows(name, rankings):

    rows = []

    for ranking in rankings:

        for metric in ranking.summaries:

            first = metric.first.mean_ranking
            second = metric.second.mean_ranking

            first_scores = {
                item.model_name: item.score
                for item in first.rankings
            }

            second_scores = {
                item.model_name: item.score
                for item in second.rankings
            }

            for pair in metric.pairwise:

                a = pair.model_a
                b = pair.model_b

                rows.append({
                    "dataset": name,
                    "family": ranking.family,
                    "metric": metric.metric_name,
                    "n_seeds": pair.n_seeds,
                    "model_a": a,
                    "model_b": b,
                    "first_protocol": metric.first.protocol,
                    "second_protocol": metric.second.protocol,
                    "first_mean_a": first_scores[a],
                    "first_mean_b": first_scores[b],
                    "second_mean_a": second_scores[a],
                    "second_mean_b": second_scores[b],
                    "first_mean_top": "|".join(
                        first.top_models
                    ),
                    "second_mean_top": "|".join(
                        second.top_models
                    ),
                    "strict_reversals": pair.reversal_count,
                    "reversal_fraction": pair.reversal_fraction,
                    "tie_transitions": pair.tie_transition_count,
                    "unchanged_top_sets": metric.unchanged_top_sets,
                    "partial_top_set_changes":
                        metric.partial_top_set_changes,
                    "disjoint_top_sets": metric.disjoint_top_sets,
                })

    return rows


def emg_rows(sensitivity, matched):

    rows = []

    for model in sensitivity.model_results:

        for metric_name in METRICS:

            metric = getattr(model, metric_name)

            first = metric.mean_random_row
            second = metric.mean_group_separated

            rows.append({
                "family": "regular",
                "model": model.model_name,
                "metric": metric.metric_name,
                "first_protocol": "random_row",
                "second_protocol": "group_separated",
                "first_score": first,
                "second_score": second,
                "gap_pp": (first - second) * 100,
            })

    for summary in matched.summaries:

        rows.append({
            "family": "matched",
            "model": summary.model_name,
            "metric": summary.metric_name,
            "first_protocol": "overlap",
            "second_protocol": "clean",
            "first_score": summary.mean_overlap,
            "second_score": summary.mean_clean,
            "gap_pp": summary.mean_gap_pp,
        })

    return rows


def compare_rows(name, reference, actual):

    keys = REFERENCES[name]

    require(
        len(reference) == len(actual) == 8,
        f"{name}: unexpected row count.",
    )

    def index_rows(rows):

        result = {}

        for row in rows:

            key = tuple(str(row[field]) for field in keys)

            require(
                key not in result,
                f"{name}: duplicate record.",
            )

            result[key] = row

        return result

    expected = index_rows(reference)
    observed = index_rows(actual)

    require(
        expected.keys() == observed.keys(),
        f"{name}: record identifiers differ.",
    )

    maximum_difference = 0.0
    fields_compared = 0

    for key, expected_row in expected.items():

        actual_row = observed[key]

        require(
            expected_row.keys() == actual_row.keys(),
            f"{name}: schema differs.",
        )

        for field, expected_value in expected_row.items():

            actual_value = actual_row[field]

            if field in TEXT_FIELDS:

                valid = (
                    str(expected_value) == str(actual_value)
                )

            elif field in INTEGER_FIELDS:

                valid = (
                    int(str(expected_value))
                    == int(str(actual_value))
                )

            else:

                a = float(expected_value)
                b = float(actual_value)

                difference = abs(a - b)

                valid = (
                    math.isfinite(a)
                    and math.isfinite(b)
                    and difference <= TOLERANCE
                )

                maximum_difference = max(
                    maximum_difference,
                    difference,
                )

            require(
                valid,
                f"{name}: mismatch {key} / {field}: "
                f"expected={expected_value}, actual={actual_value}",
            )

            fields_compared += 1

    return {
        "records": len(reference),
        "fields_compared": fields_compared,
        "maximum_absolute_difference": maximum_difference,
    }


def read_reference(path):

    with path.open(
        newline="",
        encoding="utf-8",
    ) as stream:

        return list(csv.DictReader(stream))


def main():

    parser = argparse.ArgumentParser(
        description="Reproduce ModelTrust aggregate benchmarks."
    )

    parser.add_argument("--har-dir", required=True, type=Path)
    parser.add_argument("--parkinsons-csv", required=True, type=Path)
    parser.add_argument("--emg-zip", required=True, type=Path)
    parser.add_argument("--references", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)

    args = parser.parse_args()

    require(
        not args.output.exists(),
        "Output directory already exists.",
    )

    reference_paths = {
        name: args.references / name
        for name in REFERENCES
    }

    reference_hashes = {
        name: checksum(path)
        for name, path in reference_paths.items()
    }

    reference_rows = {
        name: read_reference(path)
        for name, path in reference_paths.items()
    }

    generated = {
        name: []
        for name in REFERENCES
    }

    total_fits = 0

    for name, frame, target, group in (
        (
            "UCI HAR",
            load_har(args.har_dir),
            "target",
            "group_id",
        ),
        (
            "Parkinsons",
            load_parkinsons(args.parkinsons_csv),
            "class",
            "id",
        ),
    ):

        print("\n==========", name, "==========", flush=True)

        sensitivity, matched, rankings, fits = (
            evaluate_dataset(frame, target, group)
        )

        total_fits += fits

        generated["day14_sensitivity_summary.csv"].extend(
            sensitivity_rows(name, sensitivity)
        )

        generated["day15_matched_summary.csv"].extend(
            matched_rows(name, matched)
        )

        generated["day17_ranking_summary.csv"].extend(
            ranking_rows(name, rankings)
        )

        print("[PASS] 40 model fits", flush=True)

    print("\n========== EMG ==========", flush=True)

    frame, preparation = load_emg(args.emg_zip)

    # Historical EMG evaluation loaded a prepared CSV.
    # Reproduce the serialization step without saving data.

    frame = pd.read_csv(
        io.StringIO(frame.to_csv(index=False))
    )

    sensitivity, matched, rankings, fits = (
        evaluate_dataset(frame, "target", "group_id")
    )

    total_fits += fits

    generated["day23_emg_benchmark_summary.csv"] = (
        emg_rows(sensitivity, matched)
    )

    print("[PASS] 40 model fits", flush=True)

    require(total_fits == 120, "Unexpected total model fits.")

    verification = {}

    print("\n========== REFERENCE COMPARISON ==========")

    for name, rows in generated.items():

        verification[name] = compare_rows(
            name,
            reference_rows[name],
            rows,
        )

        require(
            checksum(reference_paths[name])
            == reference_hashes[name],
            "Reference summary modified.",
        )

        print("[PASS]", name, verification[name])

    for name, digest in HAR_HASHES.items():
        verify_source(args.har_dir / name, digest)

    verify_source(args.parkinsons_csv, PARKINSONS_HASH)
    verify_source(args.emg_zip, EXPECTED_HASH)

    total_records = sum(
        result["records"]
        for result in verification.values()
    )

    require(total_records == 32, "Unexpected record count.")

    args.output.mkdir(parents=True, exist_ok=False)

    for name, rows in generated.items():

        with (args.output / name).open(
            "x",
            newline="",
            encoding="utf-8",
        ) as stream:

            writer = csv.DictWriter(
                stream,
                fieldnames=list(reference_rows[name][0]),
            )

            writer.writeheader()
            writer.writerows(rows)

        compare_rows(
            name,
            reference_rows[name],
            read_reference(args.output / name),
        )

    report = {
        "python": platform.python_version(),
        "dependencies": {
            name: version(name)
            for name in (
                "modeltrust-ai",
                "numpy",
                "pandas",
                "scikit-learn",
                "scipy",
            )
        },
        "configuration": CONFIG,
        "fixed_test_fraction": 0.50,
        "tolerance": TOLERANCE,
        "model_fits": total_fits,
        "aggregate_records": total_records,
        "verification": verification,
    }

    with (args.output / "verification.json").open(
        "x",
        encoding="utf-8",
    ) as stream:

        json.dump(
            report,
            stream,
            indent=2,
            allow_nan=False,
        )

    print("\n========== FINAL VERIFICATION ==========")
    print("Model fits:", total_fits)
    print("Aggregate records:", total_records)
    print("[PASS] Original sources and references unchanged")
    print("BENCHMARK REPRODUCTION: PASSED")


if __name__ == "__main__":
    main()
