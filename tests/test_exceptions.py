from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.exception_handlers import register_exception_handlers
from app.core.exceptions import DependencyUnavailable


app = FastAPI()
register_exception_handlers(app)


@app.get("/test-failure")
def failing_endpoint():
    raise DependencyUnavailable("Qdrant")


client = TestClient(app)


def test_dependency_failure_returns_503():
    response = client.get("/test-failure")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == (
        "DEPENDENCY_UNAVAILABLE"
    )