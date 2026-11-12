from fastapi.testclient import TestClient

from evalharness.api.main import app


def test_health():
    client = TestClient(app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_runs_list_and_404():
    client = TestClient(app)
    resp = client.get("/api/runs")
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)
    assert client.get("/api/runs/99999").status_code == 404


def test_dashboard_loads():
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Eval runs" in resp.text
