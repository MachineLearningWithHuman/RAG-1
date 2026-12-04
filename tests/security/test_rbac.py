def test_viewer_cannot_upload(
    client,
    viewer_headers,
):
    response = client.post(
        "/ingest",
        headers=viewer_headers,
    )

    assert response.status_code == 403


def test_editor_can_access_upload_permission(
    client,
    editor_headers,
):
    response = client.post(
        "/ingest",
        headers=editor_headers,
    )

    # A missing file may produce 422.
    # It should not produce an authorization failure.
    assert response.status_code != 403
