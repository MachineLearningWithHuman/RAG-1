from fastapi.testclient import TestClient


def test_health_endpoint(client: TestClient):
    response = client.get("/health")

    assert response.status_code == 200


def test_protected_endpoint_rejects_missing_token(
    client: TestClient,
):
    response = client.get("/auth/me")

    assert response.status_code == 401


def test_protected_endpoint_rejects_invalid_token(
    client: TestClient,
):
    response = client.get(
        "/auth/me",
        headers={
            "Authorization": "Bearer invalid-token"
        },
    )

    assert response.status_code == 401
