import pytest

from conftest import needs_data, needs_model

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from bulbula.api import app
    return TestClient(app)


@needs_data
@needs_model
def test_health_and_series(client):
    assert client.get("/api/health").json()["status"] == "ok"
    ids = {s["id"] for s in client.get("/api/series").json()}
    assert {"nifty50", "djia", "btc"} <= ids


@needs_data
@needs_model
def test_score_endpoint_returns_a_full_reading(client):
    out = client.get("/api/score/nifty50").json()
    assert 0.0 <= out["score"] <= 1.0
    assert out["state"] in {"Calm", "Watch", "Froth", "Critical"}
    assert len(out["votes"]) == 7 and len(out["features"]) == 21
    assert out["lppls"]["windows"] == 13


@needs_data
@needs_model
def test_fit_and_predict(client):
    fit = client.post("/api/fit", json={"series": "djia", "end": "1929-09-06"}).json()
    assert len(fit["fits"]) == 13 and 0.0 <= fit["confidence"] <= 1.0
    closes = [100 * 1.004 ** i for i in range(200)]
    out = client.post("/api/predict", json={"closes": closes}).json()
    assert 0.0 <= out["score"] <= 1.0


@needs_data
@needs_model
def test_bad_requests_are_rejected(client):
    assert client.get("/api/score/nope").status_code == 404
    assert client.post("/api/predict", json={"closes": [1.0] * 10}).status_code == 422
    assert client.post("/api/predict", json={"closes": [1.0] * 199 + [-1.0]}).status_code == 422
