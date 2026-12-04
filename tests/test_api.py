from fastapi.testclient import TestClient

from lecturelens.api import app


def test_health_says_the_server_is_running():
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
