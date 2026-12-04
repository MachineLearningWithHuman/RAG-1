def test_tenant_cannot_read_another_tenants_document(
    client,
    tenant_a_headers,
    tenant_b_document_id,
):
    response = client.get(
        f"/documents/{tenant_b_document_id}",
        headers=tenant_a_headers,
    )

    assert response.status_code == 404


def test_tenant_cannot_delete_another_tenants_document(
    client,
    tenant_a_headers,
    tenant_b_document_id,
):
    response = client.delete(
        f"/documents/{tenant_b_document_id}",
        headers=tenant_a_headers,
    )

    assert response.status_code == 404


# Controls: without these, a 404 above could simply mean the document
# does not exist. They prove it exists, is readable by its owner, and
# survives the cross-tenant delete attempt.

def test_owner_tenant_can_read_its_document(
    client,
    tenant_b_headers,
    tenant_b_document_id,
):
    response = client.get(
        f"/documents/{tenant_b_document_id}",
        headers=tenant_b_headers,
    )

    assert response.status_code == 200
    assert response.json()["document_id"] == tenant_b_document_id


def test_document_survives_cross_tenant_delete_attempt(
    client,
    tenant_a_headers,
    tenant_b_headers,
    tenant_b_document_id,
):
    client.delete(
        f"/documents/{tenant_b_document_id}",
        headers=tenant_a_headers,
    )

    response = client.get(
        f"/documents/{tenant_b_document_id}",
        headers=tenant_b_headers,
    )

    assert response.status_code == 200


def test_tenant_document_list_excludes_other_tenants(
    client,
    tenant_a_headers,
    tenant_b_document_id,
):
    response = client.get("/documents", headers=tenant_a_headers)

    assert response.status_code == 200
    listed = {d["document_id"] for d in response.json()["documents"]}
    assert tenant_b_document_id not in listed
