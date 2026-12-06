"""Fixtures for reliability tests.

Reuses the security suite's real tenants, users and session-bound
tokens (tests/security/conftest.py), so every request here goes
through real authentication, tenant scoping and PostgreSQL. Failures
are injected per test: dead ports for Ollama, Qdrant and PostgreSQL,
a failing cross-encoder, and a killed worker process.
"""

import dataclasses
import uuid

import pytest
from sqlalchemy import text

from app.database.connection import engine


def _database_available() -> bool:
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


if _database_available():
    from tests.security.conftest import (  # noqa: F401  (pytest fixtures)
        admin_headers,
        client,
        editor_headers,
        security_data,
        tenant_b_headers,
        viewer_headers,
    )
else:
    @pytest.fixture(scope="session")
    def security_data():
        pytest.skip("PostgreSQL is not reachable")

    @pytest.fixture(scope="session")
    def client(security_data):
        pass

    @pytest.fixture
    def editor_headers(security_data):
        pass

    @pytest.fixture
    def viewer_headers(security_data):
        pass

    @pytest.fixture
    def tenant_b_headers(security_data):
        pass


# A port nothing listens on: connections are refused at once.
DEAD_URL = "http://127.0.0.1:1"


@pytest.fixture
def isolated_storage(tmp_path, monkeypatch):
    """Uploads go to a temporary directory; the real Qdrant is untouched."""

    from app.core import storage
    from app.database import ingestion_service

    monkeypatch.setattr(
        storage,
        "settings",
        dataclasses.replace(storage.settings, UPLOAD_STORAGE_DIR=str(tmp_path)),
    )
    monkeypatch.setattr(
        ingestion_service.DocumentIngestionService,
        "_cleanup_qdrant_version",
        lambda self, document_id, version: None,
    )
    return tmp_path


@pytest.fixture
def sample_file(isolated_storage):
    """A synthetic .txt upload, unique per test (never already indexed)."""

    marker = uuid.uuid4().hex
    return {
        "file": (
            f"reliability-{marker[:8]}.txt",
            f"Reliability test document {marker}. Demand forecasting uses "
            f"gradient boosting.".encode(),
            "text/plain",
        )
    }
