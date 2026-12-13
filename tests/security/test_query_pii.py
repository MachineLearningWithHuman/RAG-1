"""/query returns raw chunk text to admins only and reports redaction.

Runs the real endpoint, auth and audit path; only the RAG pipeline is
replaced by a stub.
"""

from app.api import main

CONTEXT = "Mara Okafor is the account manager. Phone: [REDACTED_PHONE]."


class StubRAG:
    def ask(self, **kwargs):
        return {
            "answer": "The phone number is [REDACTED_PHONE] [S1].",
            "sources": [{"source_id": "S1", "source": "contacts.txt"}],
            "retrieved_contexts": [CONTEXT],
            "retrieval_method": "stub",
            "abstained": False,
            "pii_redacted": True,
            "pii_redactions": {"context": 1, "answer": 1},
            "candidates_retrieved": 1,
            "final_context_count": 1,
        }


def _query(client, headers):
    return client.post(
        "/query",
        json={"question": "What is Mara's phone number?", "top_k": 1},
        headers=headers,
    )


def test_admin_receives_retrieved_contexts(client, admin_headers, monkeypatch):
    monkeypatch.setattr(main, "get_rag_service", lambda: StubRAG())

    response = _query(client, admin_headers)

    assert response.status_code == 200
    body = response.json()
    assert body["retrieved_contexts"] == [CONTEXT]
    assert body["pii_redacted"] is True


def test_viewer_and_editor_get_no_chunk_text(
    client, viewer_headers, editor_headers, monkeypatch
):
    monkeypatch.setattr(main, "get_rag_service", lambda: StubRAG())

    for headers in (viewer_headers, editor_headers):
        response = _query(client, headers)

        assert response.status_code == 200
        body = response.json()
        assert body["retrieved_contexts"] == []
        assert body["answer"] == "The phone number is [REDACTED_PHONE] [S1]."
        assert body["sources"] == [{"source_id": "S1", "source": "contacts.txt"}]
