"""API behaviour under concurrent traffic and slow or failing pipelines.

Real authentication, sessions and audit writes (PostgreSQL); the RAG
pipeline is a stub so timing is controlled and no GPU is needed.
"""

import asyncio
import threading
import time

import httpx
import pytest

from app.api import main

QUESTION = {"question": "Which algorithm is used for demand forecasting?", "top_k": 2}


class SlowPipeline:
    """Blocks like a real retrieval + generation call; records tenants."""

    def __init__(self, seconds=0.3, error=None):
        self.seconds = seconds
        self.error = error
        self.tenants = []
        self.active = 0
        self.peak = 0
        self._lock = threading.Lock()

    def ask(self, question, k, *, tenant_id, history=None):
        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.tenants.append(tenant_id)
        try:
            time.sleep(self.seconds)
            if self.error:
                raise self.error
            return {
                "answer": "Gradient boosting [S1].",
                "sources": [],
                "retrieved_contexts": [],
                "retrieval_method": "hybrid_rrf + cross_encoder",
                "candidates_retrieved": 10,
                "final_context_count": k,
            }
        finally:
            with self._lock:
                self.active -= 1


@pytest.fixture
def pipeline(monkeypatch):
    stub = SlowPipeline()
    monkeypatch.setattr(main, "get_rag_service", lambda: stub)
    return stub


def async_client():
    transport = httpx.ASGITransport(app=main.app)
    return httpx.AsyncClient(transport=transport, base_url="http://test", timeout=60)


@pytest.mark.asyncio
async def test_concurrent_queries_all_succeed_and_run_in_parallel(viewer_headers, pipeline):
    users = 20

    async with async_client() as ac:
        started = time.perf_counter()
        responses = await asyncio.gather(
            *(ac.post("/query", json=QUESTION, headers=viewer_headers) for _ in range(users))
        )
        elapsed = time.perf_counter() - started

    assert [r.status_code for r in responses] == [200] * users
    # Serial would take users * 0.3 s = 6 s.
    assert pipeline.peak > 1
    assert elapsed < users * pipeline.seconds / 2


@pytest.mark.asyncio
async def test_slow_queries_do_not_block_the_event_loop(viewer_headers, pipeline):
    pipeline.seconds = 2.0

    async with async_client() as ac:
        queries = [
            asyncio.create_task(ac.post("/query", json=QUESTION, headers=viewer_headers))
            for _ in range(5)
        ]
        await asyncio.sleep(0.3)  # queries are now blocked in their threads

        started = time.perf_counter()
        health = await ac.get("/health")
        health_latency = time.perf_counter() - started

        results = await asyncio.gather(*queries)

    assert health.status_code == 200
    assert health_latency < 0.5
    assert all(r.status_code == 200 for r in results)


def test_pipeline_crash_returns_generic_500(client, viewer_headers, pipeline):
    pipeline.seconds = 0
    pipeline.error = KeyError("internal_field_name")

    response = client.post("/query", json=QUESTION, headers=viewer_headers)

    assert response.status_code == 500
    assert response.json() == {"detail": "The RAG query could not be completed."}
    assert "internal_field_name" not in response.text


def test_tenant_always_comes_from_the_token(client, viewer_headers, security_data, pipeline):
    pipeline.seconds = 0
    body = {**QUESTION, "tenant_id": security_data["tenant_b_id"]}

    assert client.post("/query", json=body, headers=viewer_headers).status_code == 200
    assert pipeline.tenants == [security_data["tenant_a_id"]]


@pytest.mark.parametrize(
    "body",
    [
        {"question": "", "top_k": 2},
        {"question": "ok?", "top_k": 0},
        {"question": "ok?", "top_k": 11},
        {"question": "x" * 2001},
        {},
    ],
)
def test_invalid_queries_are_rejected_not_crashed(client, viewer_headers, pipeline, body):
    response = client.post("/query", json=body, headers=viewer_headers)

    assert response.status_code == 422
    assert pipeline.tenants == []  # never reached the pipeline


def test_malformed_json_is_rejected(client, viewer_headers, pipeline):
    response = client.post(
        "/query",
        content=b"{not json",
        headers={**viewer_headers, "Content-Type": "application/json"},
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_unauthenticated_burst_is_refused_cleanly(pipeline):
    async with async_client() as ac:
        responses = await asyncio.gather(*(ac.post("/query", json=QUESTION) for _ in range(30)))

    assert {r.status_code for r in responses} == {401}
    assert pipeline.tenants == []
