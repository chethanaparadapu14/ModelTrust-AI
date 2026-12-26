import importlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from modeltrust import evaluate

from dashboard.backend.app import app, evaluation_lock


client = TestClient(
    app,
    base_url="http://127.0.0.1:8000",
)

app_module = importlib.import_module("dashboard.backend.app")
evaluation_module = importlib.import_module(
    "dashboard.backend.evaluation"
)

HEADERS = {"X-ModelTrust-Request": "1"}

SMALL_CSV = b"feature,target,group_id\n1,0,A\n2,1,B\n"


@pytest.fixture(scope="module")
def synthetic_csv(tmp_path_factory):
    directory = tmp_path_factory.mktemp("dashboard-fixture")
    path = directory / "synthetic.csv"

    subprocess.run(
        [
            sys.executable,
            "examples/generate_usability_fixture.py",
            str(path),
        ],
        check=True,
        capture_output=True,
    )

    return path


def submit(content, target="target", group="group_id"):
    return client.post(
        "/api/evaluate",
        headers=HEADERS,
        files={
            "file": ("synthetic.csv", content, "text/csv"),
        },
        data={
            "target": target,
            "group": group,
        },
    )


def test_actual_evaluation_agreement(synthetic_csv, monkeypatch):
    original = synthetic_csv.read_bytes()
    temporary_paths = []

    def tracked_directory(**kwargs):
        directory = tempfile.TemporaryDirectory(**kwargs)
        temporary_paths.append(Path(directory.name))
        return directory

    monkeypatch.setattr(
        evaluation_module,
        "tempfile",
        SimpleNamespace(TemporaryDirectory=tracked_directory),
    )

    response = submit(original)

    assert response.status_code == 200, response.text

    expected = evaluate(
        synthetic_csv,
        target="target",
        group="group_id",
        objective="unseen_groups",
        dataset_name="Uploaded dataset",
    )

    result = response.json()

    assert json.loads(result["report_json"]) == json.loads(
        expected.to_json()
    )

    assert result["report_html"] == expected.to_html()

    assert synthetic_csv.read_bytes() == original

    assert temporary_paths
    assert all(not path.exists() for path in temporary_paths)


def test_same_target_and_group():
    response = submit(
        SMALL_CSV,
        target="target",
        group="target",
    )

    assert response.status_code == 422


def test_unknown_column():
    response = submit(
        SMALL_CSV,
        target="unknown",
    )

    assert response.status_code == 422


def test_invalid_ml_dataset():
    content = (
        b"feature,target,group_id\n"
        b"invalid,0,A\n"
        b"invalid,1,B\n"
    )

    response = submit(content)

    assert response.status_code == 422


def test_concurrent_evaluation_rejected():
    assert evaluation_lock.acquire(blocking=False)

    try:
        response = submit(SMALL_CSV)

        assert response.status_code == 429

    finally:
        evaluation_lock.release()


def test_evaluation_timeout(synthetic_csv, monkeypatch):
    monkeypatch.setattr(
        evaluation_module,
        "EVALUATION_TIMEOUT",
        0.001,
    )

    response = submit(synthetic_csv.read_bytes())

    assert response.status_code == 504
    assert not evaluation_lock.locked()


def test_oversized_request(monkeypatch):
    monkeypatch.setattr(
        app_module,
        "MAX_REQUEST_BYTES",
        100,
    )

    response = submit(SMALL_CSV)

    assert response.status_code == 413


def test_cross_site_rejected():
    response = client.post(
        "/api/preview",
        headers={
            **HEADERS,
            "Sec-Fetch-Site": "cross-site",
        },
        files={
            "file": ("sample.csv", SMALL_CSV, "text/csv"),
        },
    )

    assert response.status_code == 403
