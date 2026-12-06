"""A filename in the question is validated against PostgreSQL in the
caller's tenant only (real tenants, no mocks)."""

from app.retrieval.metadata_filter import resolve_tenant_document

TENANT_B_FILE = "tenant_b_confidential.txt"


def test_other_tenants_document_does_not_resolve(security_data):
    assert resolve_tenant_document(security_data["tenant_a_id"], TENANT_B_FILE) is None


def test_own_document_resolves_to_its_active_version(security_data):
    resolved = resolve_tenant_document(security_data["tenant_b_id"], TENANT_B_FILE)

    assert resolved is not None
    assert resolved.document_id == security_data["tenant_b_document_id"]
    assert resolved.version == 1


def test_lookup_is_case_insensitive_within_the_tenant(security_data):
    resolved = resolve_tenant_document(security_data["tenant_b_id"], TENANT_B_FILE.upper())

    assert resolved is not None
    assert resolved.document_id == security_data["tenant_b_document_id"]
    assert resolve_tenant_document(security_data["tenant_a_id"], TENANT_B_FILE.upper()) is None
