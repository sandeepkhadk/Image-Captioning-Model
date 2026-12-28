from fastapi.testclient import TestClient

import app as application
from app import app


client = TestClient(app)


def test_index():
    response = client.get("/")
    assert response.status_code == 200
    assert "Image Caption Studio" in response.text


def test_health():
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_model_info():
    response = client.get("/api/model")
    assert response.status_code == 200
    assert "model" in response.json()


def test_retraining_endpoint_honors_admin_token(monkeypatch):
    monkeypatch.setattr(application, "ADMIN_TOKEN", "test-secret")
    response = client.post("/api/retrain", data={"include_dataset": "false"})
    assert response.status_code == 401
