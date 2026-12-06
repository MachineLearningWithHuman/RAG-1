"""Fixtures for end-to-end tests against a RUNNING deployment.

Opt-in: set RUN_INTEGRATION_TESTS=1. Targets API_BASE_URL (default
http://localhost:8000; through Nginx use http://localhost/api). The
deployment's API, worker, PostgreSQL, Qdrant and Ollama must be up.

Two throwaway tenants with one editor each are created directly in
PostgreSQL (DATABASE_URL must reach the deployment's database), users
log in through the API, and everything the tests create is deleted
afterwards: Qdrant points, documents, jobs, sessions, audit events,
feedback, users and tenants. Synthetic data only.
"""

import os
import secrets
import uuid

import pytest
import requests

if os.getenv("RUN_INTEGRATION_TESTS") != "1":
    pytest.skip("integration tests are opt-in: set RUN_INTEGRATION_TESTS=1",
                allow_module_level=True)

BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

try:
    requests.get(f"{BASE_URL}/health/live", timeout=5).raise_for_status()
except requests.RequestException:
    pytest.skip(f"no API at {BASE_URL}", allow_module_level=True)

from sqlalchemy import delete, select, update  # noqa: E402

from app.database.audit_models import AuditEvent  # noqa: E402
from app.database.auth_models import Tenant, User  # noqa: E402
from app.database.connection import SessionLocal  # noqa: E402
from app.database.job_models import IngestionJob  # noqa: E402
from app.database.models import Document  # noqa: E402
from app.database.session_models import UserSession  # noqa: E402
from app.database.token_models import RevokedToken  # noqa: E402
from app.security.passwords import hash_password  # noqa: E402

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333").rstrip("/")
COLLECTION = os.getenv("QDRANT_HYBRID_COLLECTION", "enterprise_knowledge_hybrid")


@pytest.fixture(scope="session")
def base_url():
    return BASE_URL


@pytest.fixture(scope="session")
def tenants():
    suffix = uuid.uuid4().hex[:8]
    password = secrets.token_urlsafe(18)
    db = SessionLocal()
    data = {}
    try:
        for name in ("a", "b"):
            tenant = Tenant(name=f"Integration {name.upper()} {suffix}", slug=f"inttest-{name}-{suffix}")
            db.add(tenant)
            db.flush()
            email = f"editor-{name}-{suffix}@inttest.example.com"
            db.add(User(tenant_id=tenant.id, email=email, password_hash=hash_password(password),
                        role="editor", is_active=True))
            data[name] = {"tenant_id": str(tenant.id), "email": email}
        db.commit()
    finally:
        db.close()

    for name, tenant in data.items():
        response = requests.post(f"{BASE_URL}/auth/login",
                                 json={"email": tenant["email"], "password": password}, timeout=30)
        response.raise_for_status()
        tenant["headers"] = {"Authorization": f"Bearer {response.json()['access_token']}"}

    yield data

    tenant_ids = [uuid.UUID(t["tenant_id"]) for t in data.values()]
    for tenant_id in tenant_ids:
        requests.post(
            f"{QDRANT_URL}/collections/{COLLECTION}/points/delete",
            json={"filter": {"must": [{"key": "metadata.tenant_id",
                                       "match": {"value": str(tenant_id)}}]}},
            timeout=30,
        )
    db = SessionLocal()
    try:
        user_ids = list(db.scalars(select(User.id).where(User.tenant_id.in_(tenant_ids))))
        db.execute(delete(AuditEvent).where(
            AuditEvent.tenant_id.in_(tenant_ids) | AuditEvent.user_id.in_(user_ids)))
        db.execute(update(UserSession).where(UserSession.user_id.in_(user_ids))
                   .values(replaced_by_id=None))
        db.execute(delete(UserSession).where(UserSession.user_id.in_(user_ids)))
        db.execute(delete(RevokedToken).where(RevokedToken.user_id.in_(user_ids)))
        db.execute(delete(IngestionJob).where(IngestionJob.tenant_id.in_(tenant_ids)))
        db.execute(delete(Document).where(Document.tenant_id.in_(tenant_ids)))
        db.execute(delete(User).where(User.id.in_(user_ids)))
        db.execute(delete(Tenant).where(Tenant.id.in_(tenant_ids)))
        db.commit()
    finally:
        db.close()
