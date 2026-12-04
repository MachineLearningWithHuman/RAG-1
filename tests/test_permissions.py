
from app.security.permissions import ROLE_PERMISSIONS


def test_admin_permissions():
    assert "user:manage" in ROLE_PERMISSIONS["admin"]
    assert "document:delete" in ROLE_PERMISSIONS["admin"]


def test_editor_permissions():
    assert "document:upload" in ROLE_PERMISSIONS["editor"]
    assert "user:manage" not in ROLE_PERMISSIONS["editor"]


def test_viewer_permissions():
    assert "rag:query" in ROLE_PERMISSIONS["viewer"]
    assert "document:read" in ROLE_PERMISSIONS["viewer"]
    assert "document:upload" not in ROLE_PERMISSIONS["viewer"]
    assert "document:delete" not in ROLE_PERMISSIONS["viewer"]


def test_unknown_role_has_no_permissions():
    assert ROLE_PERMISSIONS.get("unknown", set()) == set()
