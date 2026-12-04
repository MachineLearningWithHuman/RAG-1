"""User-management API: admin-only, tenant-scoped, against real rows."""

import uuid

from sqlalchemy import select

from app.database.auth_models import User
from app.database.connection import SessionLocal
from app.database.session_models import UserSession

PASSWORD = "user-mgmt-" + uuid.uuid4().hex


def _new_email():
    return f"sectest-created-{uuid.uuid4().hex[:10]}@example.com"


def _create(client, headers, role="viewer", **extra):
    payload = {"email": _new_email(), "password": PASSWORD, "role": role, **extra}
    return client.post("/users", json=payload, headers=headers), payload


def _db_user(user_id):
    with SessionLocal() as db:
        return db.get(User, uuid.UUID(user_id))


# --- RBAC ------------------------------------------------------------

def test_viewer_cannot_list_users(client, viewer_headers):
    assert client.get("/users", headers=viewer_headers).status_code == 403


def test_editor_cannot_create_users(client, editor_headers):
    response, _ = _create(client, editor_headers)
    assert response.status_code == 403


def test_anonymous_cannot_create_users(client):
    response, _ = _create(client, {})
    assert response.status_code == 401


# --- Create ----------------------------------------------------------

def test_admin_creates_user_in_own_tenant(client, admin_headers, security_data):
    response, payload = _create(client, admin_headers, role="editor")

    assert response.status_code == 201
    body = response.json()
    assert body["email"] == payload["email"]
    assert body["role"] == "editor"
    assert "password" not in body and "password_hash" not in body

    stored = _db_user(body["id"])
    assert str(stored.tenant_id) == security_data["tenant_a_id"]
    assert stored.password_hash != PASSWORD  # hashed, not stored raw


def test_tenant_id_in_request_body_is_ignored(client, admin_headers, security_data):
    response, _ = _create(
        client, admin_headers, tenant_id=security_data["tenant_b_id"]
    )

    assert response.status_code == 201
    stored = _db_user(response.json()["id"])
    assert str(stored.tenant_id) == security_data["tenant_a_id"]


def test_duplicate_email_rejected(client, admin_headers):
    first, payload = _create(client, admin_headers)
    assert first.status_code == 201

    second = client.post("/users", json=payload, headers=admin_headers)
    assert second.status_code == 409


def test_short_password_rejected(client, admin_headers):
    response = client.post(
        "/users",
        json={"email": _new_email(), "password": "short", "role": "viewer"},
        headers=admin_headers,
    )
    assert response.status_code == 422


def test_unknown_role_rejected(client, admin_headers):
    response, _ = _create(client, admin_headers, role="superuser")
    assert response.status_code == 422


def test_created_user_can_sign_in(client, admin_headers):
    response, payload = _create(client, admin_headers)
    assert response.status_code == 201

    login = client.post(
        "/auth/login",
        json={"email": payload["email"], "password": PASSWORD},
    )
    assert login.status_code == 200


# --- List and update -------------------------------------------------

def test_list_shows_only_own_tenant(client, admin_headers, security_data):
    response = client.get("/users", headers=admin_headers)

    assert response.status_code == 200
    ids = {user["id"] for user in response.json()["users"]}
    assert security_data["a_viewer_id"] in ids
    assert security_data["b_editor_id"] not in ids


def test_admin_cannot_update_other_tenants_user(client, admin_headers, security_data):
    response = client.patch(
        f"/users/{security_data['b_editor_id']}",
        json={"is_active": False},
        headers=admin_headers,
    )
    assert response.status_code == 404
    assert _db_user(security_data["b_editor_id"]).is_active is True


def test_admin_cannot_change_own_role(client, admin_headers, security_data):
    response = client.patch(
        f"/users/{security_data['a_admin_id']}",
        json={"role": "viewer"},
        headers=admin_headers,
    )
    assert response.status_code == 400
    assert _db_user(security_data["a_admin_id"]).role == "admin"


def test_role_change_applies(client, admin_headers):
    created, _ = _create(client, admin_headers, role="viewer")
    user_id = created.json()["id"]

    response = client.patch(
        f"/users/{user_id}", json={"role": "editor"}, headers=admin_headers
    )

    assert response.status_code == 200
    assert response.json()["role"] == "editor"
    assert _db_user(user_id).role == "editor"


def test_disabling_user_revokes_sessions_and_blocks_access(client, admin_headers):
    created, payload = _create(client, admin_headers)
    user_id = created.json()["id"]

    login = client.post(
        "/auth/login",
        json={"email": payload["email"], "password": PASSWORD},
    )
    assert login.status_code == 200
    user_headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    assert client.get("/auth/me", headers=user_headers).status_code == 200

    response = client.patch(
        f"/users/{user_id}", json={"is_active": False}, headers=admin_headers
    )
    assert response.status_code == 200

    # The already-issued access token stops working immediately.
    assert client.get("/auth/me", headers=user_headers).status_code == 401

    with SessionLocal() as db:
        active = db.scalars(
            select(UserSession).where(
                UserSession.user_id == uuid.UUID(user_id),
                UserSession.revoked_at.is_(None),
            )
        ).all()
    assert active == []
