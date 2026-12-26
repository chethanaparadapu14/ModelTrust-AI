from fastapi.testclient import TestClient

from dashboard.backend.app import app


client = TestClient(
    app,
    base_url="http://127.0.0.1:8000",
)

HEADERS = {"X-ModelTrust-Request": "1"}

CSV = b"feature,target,group\n1,0,A\n2,1,B\n"


def test_health():
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["engine_version"] == "0.1.0.dev0"


def test_preview():
    response = client.post(
        "/api/preview",
        headers=HEADERS,
        files={"file": ("synthetic.csv", CSV, "text/csv")},
    )

    assert response.status_code == 200
    assert response.json() == {
        "columns": ["feature", "target", "group"],
        "rows": 2,
        "column_count": 3,
    }


def test_invalid_csv():
    response = client.post(
        "/api/preview",
        headers=HEADERS,
        files={"file": ("invalid.csv", b"", "text/csv")},
    )

    assert response.status_code == 422


def test_missing_request_header():
    response = client.post(
        "/api/preview",
        files={"file": ("sample.csv", CSV, "text/csv")},
    )

    assert response.status_code == 403


def test_external_origin_rejected():
    response = client.post(
        "/api/preview",
        headers={
            **HEADERS,
            "Origin": "https://example.com",
        },
        files={"file": ("sample.csv", CSV, "text/csv")},
    )

    assert response.status_code == 403


def test_host_restriction():
    response = client.get(
        "/api/health",
        headers={"Host": "example.com"},
    )

    assert response.status_code == 400


def test_wrong_content_type():
    response = client.post(
        "/api/preview",
        headers=HEADERS,
        json={"data": "invalid"},
    )

    assert response.status_code == 415


def test_no_cache():
    response = client.get("/api/health")

    assert response.headers["cache-control"] == "no-store"
