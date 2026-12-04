"""/query must answer 504 when the overall deadline expires.

Runs the real endpoint, auth and audit path; only the slow RAG
pipeline and the deadline length are replaced.
"""

import dataclasses
import threading

from app.api import main


def test_query_returns_504_when_deadline_expires(
    client, viewer_headers, monkeypatch
):
    release = threading.Event()

    class SlowRAG:
        def ask(self, **kwargs):
            # Simulates a hung Ollama call; released after the test.
            release.wait(5)
            return {}

    monkeypatch.setattr(main, "get_rag_service", lambda: SlowRAG())
    monkeypatch.setattr(
        main,
        "settings",
        dataclasses.replace(main.settings, QUERY_DEADLINE_SECONDS=1),
    )

    try:
        response = client.post(
            "/query",
            json={"question": "What is the refund policy?", "top_k": 3},
            headers=viewer_headers,
        )
    finally:
        release.set()

    assert response.status_code == 504
    assert response.json() == {
        "error": {
            "code": "REQUEST_TIMEOUT",
            "message": "The request exceeded its time limit",
        }
    }
