"""Fixtures for security tests.

These use REAL rows in the test database (two tenants, users with
different roles, a document owned by tenant B) so that tenant and
role checks are exercised end to end, not mocked. Tokens are minted
with real session rows, so every request goes through the full
access-token validation (signature, revocation, active session,
active user and tenant).

Everything created here is deleted when the test session ends.
Requires the Postgres container to be running; the tests are skipped
otherwise.
"""

import uuid

import pytest
from sqlalchemy import delete, select, text, update

from app.database.connection import SessionLocal, engine


def _database_available() -> bool:
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


if not _database_available():
    pytest.skip(
        "PostgreSQL is not reachable; start it with "
        "docker compose -f deployment/docker-compose.yml up -d",
        allow_module_level=True,
    )


from fastapi.testclient import TestClient  # noqa: E402

from app.api.main import app  # noqa: E402
from app.database.audit_models import AuditEvent  # noqa: E402
from app.database.auth_models import Tenant, User  # noqa: E402
from app.database.models import Document, DocumentVersion  # noqa: E402
from app.database.session_models import UserSession  # noqa: E402
from app.database.token_models import RevokedToken  # noqa: E402
from app.security.jwt import create_access_token  # noqa: E402
from app.security.passwords import hash_password  # noqa: E402
from app.security.sessions import create_session  # noqa: E402

# Never used to log in (tokens are minted directly), but stored as a
# real hash so the user rows are realistic.
_TEST_PASSWORD = "security-test-" + uuid.uuid4().hex


@pytest.fixture(scope="session")
def security_data():
    """Two tenants with users and a tenant-B document; torn down after."""

    suffix = uuid.uuid4().hex[:8]
    password_hash = hash_password(_TEST_PASSWORD)
    db = SessionLocal()

    tenant_a = Tenant(name=f"sectest-a-{suffix}", slug=f"sectest-a-{suffix}", is_active=True)
    tenant_b = Tenant(name=f"sectest-b-{suffix}", slug=f"sectest-b-{suffix}", is_active=True)
    db.add_all([tenant_a, tenant_b])
    db.flush()

    def make_user(tenant, role):
        user = User(
            tenant_id=tenant.id,
            email=f"sectest-{role}-{tenant.slug}@example.com",
            password_hash=password_hash,
            role=role,
            is_active=True,
        )
        db.add(user)
        return user

    users = {
        "a_admin": make_user(tenant_a, "admin"),
        "a_viewer": make_user(tenant_a, "viewer"),
        "a_editor": make_user(tenant_a, "editor"),
        "b_editor": make_user(tenant_b, "editor"),
    }
    db.flush()

    document_b = Document(
        tenant_id=tenant_b.id,
        owner_user_id=users["b_editor"].id,
        filename="tenant_b_confidential.txt",
        document_hash="0" * 64,
        file_type="txt",
        current_version=1,
        status="indexed",
        chunk_count=0,
    )
    db.add(document_b)
    db.flush()
    db.add(
        DocumentVersion(
            document_id=document_b.id,
            version=1,
            document_hash="0" * 64,
            chunk_count=0,
            status="indexed",
        )
    )

    # One real session per user, and an access token bound to it.
    tokens = {}
    for key, user in users.items():
        _, session = create_session(db, user, "pytest", "127.0.0.1")
        tokens[key] = create_access_token(user, session.family_id)

    db.commit()

    data = {
        "tenant_ids": [tenant_a.id, tenant_b.id],
        "tenant_a_id": str(tenant_a.id),
        "tenant_b_id": str(tenant_b.id),
        "b_editor_id": str(users["b_editor"].id),
        "a_admin_id": str(users["a_admin"].id),
        "a_viewer_id": str(users["a_viewer"].id),
        "user_ids": [user.id for user in users.values()],
        "tokens": tokens,
        "tenant_b_document_id": str(document_b.id),
    }
    db.close()

    yield data

    # Teardown: children before parents.
    db = SessionLocal()
    try:
        tenant_ids = data["tenant_ids"]
        # Includes users that tests created through the API.
        user_ids = list(db.scalars(select(User.id).where(User.tenant_id.in_(tenant_ids))))
        db.execute(delete(AuditEvent).where(
            AuditEvent.tenant_id.in_(tenant_ids) | AuditEvent.user_id.in_(user_ids)
        ))
        db.execute(update(UserSession).where(UserSession.user_id.in_(user_ids)).values(replaced_by_id=None))
        db.execute(delete(UserSession).where(UserSession.user_id.in_(user_ids)))
        db.execute(delete(RevokedToken).where(RevokedToken.user_id.in_(user_ids)))
        db.execute(delete(Document).where(Document.tenant_id.in_(tenant_ids)))  # versions cascade
        db.execute(delete(User).where(User.id.in_(user_ids)))
        db.execute(delete(Tenant).where(Tenant.id.in_(tenant_ids)))
        db.commit()
    finally:
        db.close()


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:
        yield test_client


def _bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def admin_headers(security_data):
    return _bearer(security_data["tokens"]["a_admin"])


@pytest.fixture
def viewer_headers(security_data):
    return _bearer(security_data["tokens"]["a_viewer"])


@pytest.fixture
def editor_headers(security_data):
    return _bearer(security_data["tokens"]["a_editor"])


@pytest.fixture
def tenant_a_headers(security_data):
    # Tenant A editor: has document:read and document:delete, so a
    # 404 on tenant B's document can only come from tenant isolation,
    # not from a missing permission.
    return _bearer(security_data["tokens"]["a_editor"])


@pytest.fixture
def tenant_b_headers(security_data):
    return _bearer(security_data["tokens"]["b_editor"])


@pytest.fixture
def tenant_b_document_id(security_data):
    return security_data["tenant_b_document_id"]
