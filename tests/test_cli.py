"""Tests for the ModelTrust command-line interface."""

import json
import shutil
import subprocess
import sys

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

import modeltrust.cli as cli

from modeltrust import EvaluationAPIError


@pytest.fixture
def source(tmp_path):

    path = tmp_path / "dataset.csv"

    path.write_text(
        "feature,target,group_id\n0,0,1\n",
        encoding="utf-8",
    )

    return path


def arguments(source, output=None):

    args = [
        "evaluate",
        str(source),
        "--target", "target",
        "--group", "group_id",
        "--objective", "unseen_groups",
    ]

    if output is not None:
        args.extend(["--output", str(output)])

    return args


class FakeReport:

    def __init__(self):
        self.saved = []

    def save(self, path):

        self.saved.append(path)

        with path.open("x", encoding="utf-8") as stream:
            stream.write("Test report")

        return path


@pytest.mark.parametrize(
    "flags",
    [
        ["--help"],
        ["--version"],
        ["evaluate", "--help"],
    ],
)
def test_help_and_version_without_training(
    monkeypatch, flags, capsys,
):
    evaluation = Mock()
    monkeypatch.setattr(cli, "evaluate", evaluation)

    with pytest.raises(SystemExit) as error:
        cli.main(flags)

    assert error.value.code == 0
    assert capsys.readouterr().out
    evaluation.assert_not_called()


@pytest.mark.parametrize(
    "flags",
    [
        [],
        ["unknown"],
        ["evaluate"],
        ["evaluate", "dataset.csv"],
        ["evaluate", "--unknown"],
    ],
)
def test_invalid_command(flags, monkeypatch):

    evaluation = Mock()
    monkeypatch.setattr(cli, "evaluate", evaluation)

    with pytest.raises(SystemExit) as error:
        cli.main(flags)

    assert error.value.code == 2
    evaluation.assert_not_called()


@pytest.mark.parametrize(
    "option,value",
    [
        ("--models", "unknown_model"),
        ("--seeds", "not_an_integer"),
        ("--objective", "regression"),
        ("--test-size", "invalid"),
        ("--n-candidates", "invalid"),
        ("--fixed-test-fraction", "invalid"),
        ("--n-bootstrap", "invalid"),
        ("--confidence-level", "invalid"),
        ("--bootstrap-seed", "invalid"),
    ],
)
def test_invalid_parser_values(
    source, tmp_path, option, value, monkeypatch,
):

    evaluation = Mock()
    monkeypatch.setattr(cli, "evaluate", evaluation)

    output = tmp_path / "report.json"

    args = arguments(source, output) + [option, value]

    with pytest.raises(SystemExit) as error:
        cli.main(args)

    assert error.value.code == 2
    evaluation.assert_not_called()
    assert not output.exists()


@pytest.mark.parametrize(
    "missing_option",
    [
        "--target",
        "--group",
        "--objective",
        "--output",
    ],
)
def test_missing_required_arguments(
    source, tmp_path, missing_option, monkeypatch,
):

    evaluation = Mock()
    monkeypatch.setattr(cli, "evaluate", evaluation)

    output = tmp_path / "report.json"

    args = arguments(source, output)

    index = args.index(missing_option)
    del args[index:index + 2]

    with pytest.raises(SystemExit) as error:
        cli.main(args)

    assert error.value.code == 2
    evaluation.assert_not_called()


@pytest.mark.parametrize(
    "extension",
    [".html", ".json", ".HTML", ".JSON"],
)
def test_valid_output_preflight(
    source, tmp_path, extension,
):

    output = tmp_path / f"report{extension}"

    dataset, destinations = cli._preflight(
        str(source),
        [str(output)],
    )

    assert dataset == source
    assert destinations == (output,)


@pytest.mark.parametrize(
    "extension",
    [".pdf", ".txt", ".csv", ""],
)
def test_invalid_output_extensions(
    source, tmp_path, extension, monkeypatch,
):

    evaluation = Mock()
    monkeypatch.setattr(cli, "evaluate", evaluation)

    output = tmp_path / f"report{extension}"

    assert cli.main(arguments(source, output)) == 2

    evaluation.assert_not_called()
    assert not output.exists()


def test_missing_input_file(tmp_path, monkeypatch):

    evaluation = Mock()
    monkeypatch.setattr(cli, "evaluate", evaluation)

    source = tmp_path / "missing.csv"
    output = tmp_path / "report.json"

    assert cli.main(arguments(source, output)) == 2

    evaluation.assert_not_called()


def test_input_is_directory(tmp_path, monkeypatch):

    evaluation = Mock()
    monkeypatch.setattr(cli, "evaluate", evaluation)

    source = tmp_path / "directory.csv"
    source.mkdir()

    assert cli.main(
        arguments(source, tmp_path / "report.json")
    ) == 2

    evaluation.assert_not_called()


def test_unsupported_input_format(tmp_path, monkeypatch):

    evaluation = Mock()
    monkeypatch.setattr(cli, "evaluate", evaluation)

    source = tmp_path / "dataset.txt"
    source.write_text("example")

    assert cli.main(
        arguments(source, tmp_path / "report.json")
    ) == 2

    evaluation.assert_not_called()


@pytest.mark.parametrize("extension", [".html", ".json"])
def test_existing_output_protected(
    source, tmp_path, extension, monkeypatch,
):

    evaluation = Mock()
    monkeypatch.setattr(cli, "evaluate", evaluation)

    output = tmp_path / f"report{extension}"

    output.write_bytes(b"important existing content")

    assert cli.main(arguments(source, output)) == 2

    assert output.read_bytes() == (
        b"important existing content"
    )

    evaluation.assert_not_called()


def test_output_parent_missing(
    source, tmp_path, monkeypatch,
):

    evaluation = Mock()
    monkeypatch.setattr(cli, "evaluate", evaluation)

    output = tmp_path / "missing_directory/report.json"

    assert cli.main(arguments(source, output)) == 2

    assert not output.parent.exists()
    evaluation.assert_not_called()


def test_output_directory_rejected(
    source, tmp_path, monkeypatch,
):

    evaluation = Mock()
    monkeypatch.setattr(cli, "evaluate", evaluation)

    output = tmp_path / "report.html"
    output.mkdir()

    assert cli.main(arguments(source, output)) == 2

    evaluation.assert_not_called()


@pytest.mark.parametrize("broken", [True, False])
def test_output_symbolic_link_rejected(
    source, tmp_path, monkeypatch, broken,
):

    evaluation = Mock()
    monkeypatch.setattr(cli, "evaluate", evaluation)

    target = tmp_path / "target_file"

    if not broken:
        target.write_text("protected")

    output = tmp_path / "report.json"

    try:
        output.symlink_to(target)
    except OSError:
        pytest.skip("Symbolic links unavailable")

    assert cli.main(arguments(source, output)) == 2

    assert output.is_symlink()
    evaluation.assert_not_called()

    if not broken:
        assert target.read_text() == "protected"


def test_output_alias_to_input(
    source, tmp_path, monkeypatch,
):

    evaluation = Mock()
    monkeypatch.setattr(cli, "evaluate", evaluation)

    original = source.read_bytes()

    output = tmp_path / "report.json"

    try:
        output.symlink_to(source)
    except OSError:
        pytest.skip("Symbolic links unavailable")

    assert cli.main(arguments(source, output)) == 2

    assert source.read_bytes() == original
    evaluation.assert_not_called()


def test_duplicate_output_path(
    source, tmp_path, monkeypatch,
):

    evaluation = Mock()
    monkeypatch.setattr(cli, "evaluate", evaluation)

    output = tmp_path / "report.json"

    args = arguments(source, output) + [
        "--output", str(output),
    ]

    assert cli.main(args) == 2
    evaluation.assert_not_called()


def test_duplicate_output_format(
    source, tmp_path, monkeypatch,
):

    evaluation = Mock()
    monkeypatch.setattr(cli, "evaluate", evaluation)

    first = tmp_path / "first.json"
    second = tmp_path / "second.JSON"

    args = arguments(source, first) + [
        "--output", str(second),
    ]

    assert cli.main(args) == 2
    evaluation.assert_not_called()


def test_too_many_outputs(
    source, tmp_path, monkeypatch,
):

    evaluation = Mock()
    monkeypatch.setattr(cli, "evaluate", evaluation)

    args = arguments(
        source,
        tmp_path / "first.json",
    ) + [
        "--output", str(tmp_path / "second.html"),
        "--output", str(tmp_path / "third.json"),
    ]

    assert cli.main(args) == 2
    evaluation.assert_not_called()


def test_empty_output(source, monkeypatch):

    evaluation = Mock()
    monkeypatch.setattr(cli, "evaluate", evaluation)

    assert cli.main(arguments(source, "")) == 2

    evaluation.assert_not_called()


def test_empty_input(tmp_path, monkeypatch):

    evaluation = Mock()
    monkeypatch.setattr(cli, "evaluate", evaluation)

    assert cli.main(
        arguments("", tmp_path / "report.html")
    ) == 2

    evaluation.assert_not_called()


def test_api_defaults_preserved(
    source, tmp_path, monkeypatch,
):

    report = FakeReport()
    evaluation = Mock(return_value=report)

    monkeypatch.setattr(cli, "evaluate", evaluation)

    output = tmp_path / "report.json"

    assert cli.main(arguments(source, output)) == 0

    evaluation.assert_called_once_with(
        source,
        target="target",
        group="group_id",
        objective="unseen_groups",
    )

    assert report.saved == [output]


def test_all_optional_arguments_forwarded(
    source, tmp_path, monkeypatch,
):

    report = FakeReport()
    evaluation = Mock(return_value=report)

    monkeypatch.setattr(cli, "evaluate", evaluation)

    output = tmp_path / "report.html"

    args = arguments(source, output) + [
        "--dataset-name", "Custom dataset",
        "--exclude", "id",
        "--exclude", "timestamp",
        "--models", "knn", "logistic_regression",
        "--seeds", "42", "123",
        "--test-size", "0.25",
        "--n-candidates", "50",
        "--fixed-test-fraction", "0.60",
        "--n-bootstrap", "1500",
        "--confidence-level", "0.90",
        "--bootstrap-seed", "202",
    ]

    assert cli.main(args) == 0

    evaluation.assert_called_once_with(
        source,
        target="target",
        group="group_id",
        objective="unseen_groups",
        dataset_name="Custom dataset",
        exclude=["id", "timestamp"],
        models=["knn", "logistic_regression"],
        seeds=[42, 123],
        test_size=0.25,
        n_candidates=50,
        fixed_test_fraction=0.60,
        n_bootstrap=1500,
        confidence_level=0.90,
        bootstrap_seed=202,
    )


def test_two_outputs_one_evaluation(
    source, tmp_path, monkeypatch,
):

    report = FakeReport()
    evaluation = Mock(return_value=report)

    monkeypatch.setattr(cli, "evaluate", evaluation)

    html = tmp_path / "report.html"
    json_path = tmp_path / "report.json"

    args = arguments(source, html) + [
        "--output", str(json_path),
    ]

    assert cli.main(args) == 0

    evaluation.assert_called_once()

    assert report.saved == [html, json_path]
    assert html.is_file()
    assert json_path.is_file()


def test_preflight_all_outputs_before_evaluation(
    source, tmp_path, monkeypatch,
):

    evaluation = Mock()
    monkeypatch.setattr(cli, "evaluate", evaluation)

    first = tmp_path / "valid.html"
    second = tmp_path / "existing.json"

    second.write_text("protected")

    args = arguments(source, first) + [
        "--output", str(second),
    ]

    assert cli.main(args) == 2

    evaluation.assert_not_called()
    assert not first.exists()
    assert second.read_text() == "protected"


def test_evaluation_error(
    source, tmp_path, monkeypatch, capsys,
):

    evaluation = Mock(
        side_effect=EvaluationAPIError(
            "Dataset validation failed: missing target"
        )
    )

    monkeypatch.setattr(cli, "evaluate", evaluation)

    output = tmp_path / "report.json"

    assert cli.main(arguments(source, output)) == 1

    captured = capsys.readouterr()

    assert "Dataset validation failed" in captured.err
    assert "Traceback" not in captured.err
    assert "completed successfully" not in captured.out
    assert not output.exists()


@pytest.mark.parametrize(
    "exception",
    [
        OSError("Storage unavailable"),
        ValueError("Invalid report"),
        FileExistsError("Output appeared after preflight"),
    ],
)
def test_export_error(
    source, tmp_path, monkeypatch, capsys, exception,
):

    report = Mock()
    report.save.side_effect = exception

    evaluation = Mock(return_value=report)

    monkeypatch.setattr(cli, "evaluate", evaluation)

    output = tmp_path / "report.json"

    assert cli.main(arguments(source, output)) == 1

    captured = capsys.readouterr()

    assert "report export failed" in captured.err
    assert str(exception) in captured.err
    assert "completed successfully" not in captured.out

    evaluation.assert_called_once()


def test_partial_export_failure(
    source, tmp_path, monkeypatch, capsys,
):

    first = tmp_path / "report.html"
    second = tmp_path / "report.json"

    report = Mock()

    def save(path):

        if path == second:
            raise OSError("Synthetic export failure")

        path.write_text("Successfully saved")

    report.save.side_effect = save

    evaluation = Mock(return_value=report)

    monkeypatch.setattr(cli, "evaluate", evaluation)

    args = arguments(source, first) + [
        "--output", str(second),
    ]

    assert cli.main(args) == 1

    captured = capsys.readouterr()

    assert "Previously saved report" in captured.err
    assert str(first) in captured.err

    assert first.exists()
    assert not second.exists()

    evaluation.assert_called_once()


def test_unexpected_exception_not_suppressed(
    source, tmp_path, monkeypatch,
):

    evaluation = Mock(
        side_effect=RuntimeError("Unexpected defect")
    )

    monkeypatch.setattr(cli, "evaluate", evaluation)

    with pytest.raises(
        RuntimeError,
        match="Unexpected defect",
    ):
        cli.main(
            arguments(source, tmp_path / "report.json")
        )


def test_input_file_unchanged(
    source, tmp_path, monkeypatch,
):

    original = source.read_bytes()

    evaluation = Mock(return_value=FakeReport())

    monkeypatch.setattr(cli, "evaluate", evaluation)

    assert cli.main(
        arguments(source, tmp_path / "report.json")
    ) == 0

    assert source.read_bytes() == original


def test_module_entry_point():

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "modeltrust",
            "--help",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0
    assert "evaluate" in result.stdout


def test_installed_entry_point():

    command = shutil.which("modeltrust")

    if (
        command is None
        or not Path(command).resolve().is_relative_to(
            Path(sys.prefix).resolve()
        )
    ):
        pytest.skip(
            "Console script not installed in this environment"
        )

    result = subprocess.run(
        [command, "--version"],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0
    assert "ModelTrust AI" in result.stdout


def test_real_cli_end_to_end(tmp_path):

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

    source = tmp_path / "synthetic dataset.csv"
    html = tmp_path / "output report.html"
    json_path = tmp_path / "output report.json"

    frame.to_csv(source, index=False)
    original = source.read_bytes()

    args = arguments(source, html) + [
        "--output", str(json_path),
        "--dataset-name", "CLI Test",
        "--seeds", "42", "123",
    ]

    result = subprocess.run(
        [sys.executable, "-m", "modeltrust", *args],
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert result.returncode == 0, result.stderr

    assert html.is_file()
    assert json_path.is_file()

    payload = json.loads(
        json_path.read_text(encoding="utf-8")
    )

    assert payload["dataset_name"] == "CLI Test"

    assert payload["recommendation"][
        "recommended_protocol"
    ] == "group_separated"

    assert not payload["recommendation"][
        "missing_evidence"
    ]

    assert "<html" in html.read_text(
        encoding="utf-8"
    ).lower()

    assert source.read_bytes() == original

    assert "completed successfully" in result.stdout
