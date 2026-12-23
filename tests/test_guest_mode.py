from fastapi.testclient import TestClient

from main import app


def test_guest_can_access_prediction_support_endpoints_without_login():
    client = TestClient(app)

    me = client.get("/auth/me")
    assert me.status_code == 200
    assert me.json()["require_login"] is False
    assert me.json()["user"]["username"] == "guest"

    assert client.get("/kernels").status_code == 200
    assert client.get("/reference").status_code == 200


def test_guest_mode_does_not_create_an_authenticated_account():
    client = TestClient(app)
    me = client.get("/auth/me").json()

    assert me["user"]["id"] == 0
    assert me["user"]["username"] == "guest"
