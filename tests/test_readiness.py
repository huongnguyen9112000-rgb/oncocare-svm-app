from fastapi.testclient import TestClient

from main import app


def test_readiness_reports_model_database_and_kernel_state():
    response = TestClient(app).get("/ready")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ready"
    assert payload["model_loaded"] is True
    assert payload["database"] in {"sqlite", "postgresql"}
    assert payload["kernel_training"] in {"ready", "running"}
    assert payload["model_version"]
