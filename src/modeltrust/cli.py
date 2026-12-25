"""Command-line interface for ModelTrust AI."""

import argparse
import sys

from importlib.metadata import (
    version,
    PackageNotFoundError,
)
from pathlib import Path

from .api import evaluate, EvaluationAPIError
from .training import SUPPORTED_MODELS


class CLIInputError(ValueError):
    """Invalid command-line input or destination."""


def _package_version():
    try:
        return version("modeltrust-ai")
    except PackageNotFoundError:
        return "not installed"


def build_parser():

    parser = argparse.ArgumentParser(
        prog="modeltrust",
        description=(
            "Deployment-aware ML evaluation "
            "and model selection reliability."
        ),
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"ModelTrust AI {_package_version()}",
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    evaluation = commands.add_parser(
        "evaluate",
        help="Evaluate reliability on unseen groups.",
        description=(
            "Evaluate grouped numerical classification "
            "and generate HTML or JSON reliability reports."
        ),
    )

    evaluation.add_argument(
        "data",
        help="Path to a local CSV dataset.",
    )

    evaluation.add_argument(
        "--target",
        required=True,
        help="Target column name.",
    )

    evaluation.add_argument(
        "--group",
        required=True,
        help="Group identifier column name.",
    )

    evaluation.add_argument(
        "--objective",
        required=True,
        choices=("unseen_groups",),
        help="Deployment evaluation objective.",
    )

    evaluation.add_argument(
        "--output",
        action="append",
        required=True,
        metavar="PATH",
        help=(
            "Output .html or .json path. Repeat to "
            "generate both formats from one evaluation."
        ),
    )

    evaluation.add_argument(
        "--exclude",
        action="append",
        default=argparse.SUPPRESS,
        metavar="COLUMN",
        help="Additional excluded column. Repeat as needed.",
    )

    evaluation.add_argument(
        "--dataset-name",
        default=argparse.SUPPRESS,
        help="Human-readable dataset name.",
    )

    evaluation.add_argument(
        "--models",
        nargs="+",
        choices=SUPPORTED_MODELS,
        default=argparse.SUPPRESS,
        help="Models to evaluate.",
    )

    evaluation.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=argparse.SUPPRESS,
        help="Random seeds.",
    )

    evaluation.add_argument(
        "--test-size",
        type=float,
        default=argparse.SUPPRESS,
        help="Requested test fraction.",
    )

    evaluation.add_argument(
        "--n-candidates",
        type=int,
        default=argparse.SUPPRESS,
        help="Number of group split candidates.",
    )

    evaluation.add_argument(
        "--fixed-test-fraction",
        type=float,
        default=argparse.SUPPRESS,
        help="Matched fixed test fraction.",
    )

    evaluation.add_argument(
        "--n-bootstrap",
        type=int,
        default=argparse.SUPPRESS,
        help="Number of group bootstrap repetitions.",
    )

    evaluation.add_argument(
        "--confidence-level",
        type=float,
        default=argparse.SUPPRESS,
        help="Bootstrap confidence level.",
    )

    evaluation.add_argument(
        "--bootstrap-seed",
        type=int,
        default=argparse.SUPPRESS,
        help="Bootstrap random seed.",
    )

    return parser


def _preflight(data, outputs):

    if not isinstance(data, str) or not data.strip():
        raise CLIInputError(
            "Input path cannot be empty."
        )

    source = Path(data)

    if source.suffix.lower() != ".csv":
        raise CLIInputError(
            "Input must be a CSV file."
        )

    if not source.is_file():
        raise CLIInputError(
            f"Input file does not exist or is not "
            f"a regular file: {source}"
        )

    if not outputs or len(outputs) > 2:
        raise CLIInputError(
            "Provide one or two output destinations."
        )

    source_resolved = source.resolve(strict=True)

    destinations = []
    seen_paths = set()
    seen_formats = set()

    for output in outputs:

        if not isinstance(output, str) or not output.strip():
            raise CLIInputError(
                "Output path cannot be empty."
            )

        destination = Path(output)
        suffix = destination.suffix.lower()

        if suffix not in (".html", ".json"):
            raise CLIInputError(
                "Supported output extensions: "
                ".html and .json."
            )

        resolved = destination.resolve(strict=False)

        if resolved == source_resolved:
            raise CLIInputError(
                "Output cannot overwrite the input dataset."
            )

        if resolved in seen_paths:
            raise CLIInputError(
                f"Duplicate output destination: {destination}"
            )

        if suffix in seen_formats:
            raise CLIInputError(
                f"Duplicate output format: {suffix}"
            )

        if destination.exists() or destination.is_symlink():
            raise CLIInputError(
                f"Output already exists: {destination}"
            )

        if not destination.parent.is_dir():
            raise CLIInputError(
                f"Output parent directory does not exist: "
                f"{destination.parent}"
            )

        seen_paths.add(resolved)
        seen_formats.add(suffix)
        destinations.append(destination)

    return source, tuple(destinations)


def _run_evaluation(arguments):

    options = vars(arguments).copy()

    options.pop("command")
    data = options.pop("data")
    outputs = options.pop("output")

    try:
        source, destinations = _preflight(data, outputs)

    except (CLIInputError, OSError, RuntimeError) as exc:

        print(
            f"ModelTrust AI: input error: {exc}",
            file=sys.stderr,
        )

        return 2

    print(
        f"Evaluating dataset: {source}",
        flush=True,
    )

    try:
        report = evaluate(
            source,
            **options,
        )

    except EvaluationAPIError as exc:

        print(
            f"ModelTrust AI: evaluation failed: {exc}",
            file=sys.stderr,
        )

        return 1

    completed = []

    for destination in destinations:

        try:
            report.save(destination)

        except (OSError, ValueError) as exc:

            print(
                f"ModelTrust AI: report export failed: "
                f"{destination}: {exc}",
                file=sys.stderr,
            )

            for saved in completed:
                print(
                    f"Previously saved report: {saved}",
                    file=sys.stderr,
                )

            return 1

        completed.append(destination)

        print(f"Report saved: {destination}")

    print("Evaluation completed successfully.")

    return 0


def main(argv=None):
    """Command-line entry point."""

    parser = build_parser()

    arguments = parser.parse_args(argv)

    if arguments.command == "evaluate":
        return _run_evaluation(arguments)

    parser.error("Unsupported command.")


if __name__ == "__main__":
    raise SystemExit(main())
