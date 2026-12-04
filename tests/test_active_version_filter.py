from app.retrieval.active_version_filter import (
    build_active_version_filter,
)


def test_empty_active_versions_returns_none():
    assert build_active_version_filter([]) is None


def test_filter_contains_active_document():
    result = build_active_version_filter([
        {
            "document_id": "doc-123",
            "version": 2,
        }
    ])

    assert result is not None
    assert len(result.should) == 1

    conditions = result.should[0].must

    assert conditions[0].key == "metadata.document_id"
    assert conditions[1].key == "metadata.document_version"


def test_multiple_active_documents():
    result = build_active_version_filter([
        {"document_id": "doc-123", "version": 2},
        {"document_id": "doc-456", "version": 3},
    ])

    assert len(result.should) == 2