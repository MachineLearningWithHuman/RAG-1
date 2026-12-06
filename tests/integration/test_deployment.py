"""End-to-end deployment tests (opt-in, see conftest.py).

    RUN_INTEGRATION_TESTS=1 API_BASE_URL=http://localhost/api \
        python -m pytest tests/integration -v

Workflow: upload -> ingestion job -> worker -> PostgreSQL "completed"
-> Qdrant vectors -> grounded, cited answer; plus authentication,
tenant isolation, abstention, feedback and (with METRICS_URL and
METRICS_BEARER_TOKEN) the monitoring counters.

Tests run in file order and share state through the `state` dict.
"""

import os
import re
import time
import uuid

import pytest
import requests

from tests.integration.conftest import COLLECTION, QDRANT_URL

FACT = "The Zephyr calibration bay holds exactly 37 pallets and is inspected every Wednesday."
QUESTION = "How many pallets does the Zephyr calibration bay hold?"
UNANSWERABLE = "What is the parking fee at the Zephyr calibration bay?"

state = {}


def test_health_endpoint(base_url):
    response = requests.get(f"{base_url}/health", timeout=10)

    assert response.status_code == 200
    assert isinstance(response.json(), dict)


def test_liveness_and_readiness(base_url):
    assert requests.get(f"{base_url}/health/live", timeout=10).status_code == 200
    ready = requests.get(f"{base_url}/health/ready", timeout=30)
    assert ready.status_code == 200, ready.text
    assert ready.json()["status"] == "ready"


def test_valid_token_is_accepted_and_missing_token_rejected(base_url, tenants):
    assert requests.get(f"{base_url}/documents", headers=tenants["a"]["headers"], timeout=10).status_code == 200
    assert requests.get(f"{base_url}/documents", timeout=10).status_code == 401
    forged = {"Authorization": "Bearer not-a-real-token"}
    assert requests.get(f"{base_url}/documents", headers=forged, timeout=10).status_code == 401


def test_document_upload_creates_a_job(base_url, tenants):
    name = f"zephyr_{uuid.uuid4().hex[:8]}.txt"
    response = requests.post(
        f"{base_url}/ingest",
        headers=tenants["a"]["headers"],
        files={"file": (name, (FACT + "\n").encode(), "text/plain")},
        timeout=60,
    )

    assert response.status_code == 202, response.text
    body = response.json()
    assert body["job_id"]
    state.update(job_id=body["job_id"], document_id=body["document_id"], filename=name)


def test_background_ingestion_completes(base_url, tenants):
    assert "job_id" in state, "upload failed"
    deadline = time.monotonic() + float(os.getenv("INGESTION_WAIT_SECONDS", "300"))
    status = None
    while time.monotonic() < deadline:
        job = requests.get(f"{base_url}/ingestion-jobs/{state['job_id']}",
                           headers=tenants["a"]["headers"], timeout=10).json()
        status = job["status"]
        if status in ("completed", "failed"):
            break
        time.sleep(3)

    assert status == "completed", f"job status {status!r}: is a worker running?"


def test_document_metadata_is_in_postgres(base_url, tenants):
    response = requests.get(f"{base_url}/documents/{state['document_id']}",
                            headers=tenants["a"]["headers"], timeout=10)

    assert response.status_code == 200
    body = response.json()
    assert body["source"] == state["filename"]
    assert body["status"] == "indexed" and body["chunk_count"] >= 1


def test_vectors_are_in_qdrant(tenants):
    try:
        response = requests.post(
            f"{QDRANT_URL}/collections/{COLLECTION}/points/count",
            json={"exact": True, "filter": {"must": [
                {"key": "metadata.tenant_id", "match": {"value": tenants["a"]["tenant_id"]}},
                {"key": "metadata.document_id", "match": {"value": state["document_id"]}},
            ]}},
            timeout=10,
        )
    except requests.RequestException:
        pytest.skip("Qdrant is not reachable from the test host (not published)")

    assert response.json()["result"]["count"] >= 1


def test_other_tenant_cannot_read_the_document(base_url, tenants):
    response = requests.get(f"{base_url}/documents/{state['document_id']}",
                            headers=tenants["b"]["headers"], timeout=10)

    assert response.status_code == 404  # not 403: existence is not revealed


def query(base_url, headers, question):
    response = requests.post(f"{base_url}/query", headers=headers,
                             json={"question": question}, timeout=180)
    assert response.status_code == 200, response.text
    return response.json()


def test_rag_query_returns_a_grounded_cited_answer(base_url, tenants):
    result = query(base_url, tenants["a"]["headers"], QUESTION)

    assert not result["abstained"]
    assert "37" in result["answer"]
    cited = {int(n) for n in re.findall(r"\[S(\d+)\]", result["answer"])}
    assert cited, "answer has no citation"
    assert all(1 <= n <= len(result["sources"]) for n in cited)
    assert any(s["source"] == state["filename"] for s in result["sources"])
    state["answer"] = result["answer"]


def test_other_tenant_cannot_retrieve_the_document(base_url, tenants):
    result = query(base_url, tenants["b"]["headers"], QUESTION)

    assert all(s["source"] != state["filename"] for s in result["sources"])
    assert "37" not in result["answer"]


def test_unanswerable_question_abstains(base_url, tenants):
    result = query(base_url, tenants["a"]["headers"], UNANSWERABLE)

    assert result["abstained"] is True


def test_feedback_is_stored(base_url):
    from sqlalchemy import delete, select

    from app.database.connection import SessionLocal
    from app.database.feedback_models import RAGFeedback

    request_id = f"inttest-{uuid.uuid4().hex[:12]}"
    response = requests.post(f"{base_url}/feedback", json={
        "request_id": request_id, "question": QUESTION,
        "answer": state.get("answer", "n/a"), "rating": 5,
    }, timeout=10)
    assert response.status_code == 200, response.text

    db = SessionLocal()
    try:
        stored = db.scalar(select(RAGFeedback).where(RAGFeedback.request_id == request_id))
        assert stored is not None and stored.rating == 5
        db.execute(delete(RAGFeedback).where(RAGFeedback.request_id == request_id))
        db.commit()
    finally:
        db.close()


def _metric(text: str, name: str, **labels) -> float:
    total = 0.0
    for line in text.splitlines():
        if not line.startswith(name):
            continue
        if all(f'{key}="{value}"' in line for key, value in labels.items()):
            total += float(line.rsplit(" ", 1)[1])
    return total


def test_monitoring_counters_move_with_a_query(base_url, tenants):
    metrics_url, token = os.getenv("METRICS_URL"), os.getenv("METRICS_BEARER_TOKEN")
    if not metrics_url or not token:
        pytest.skip("set METRICS_URL and METRICS_BEARER_TOKEN to check the API's metrics")
    headers = {"Authorization": f"Bearer {token}"}

    def scrape():
        response = requests.get(metrics_url, headers=headers, timeout=10)
        assert response.status_code == 200
        return response.text

    before = scrape()
    query(base_url, tenants["a"]["headers"], QUESTION)
    after = scrape()

    for name, labels in (
        ("rag_http_requests_total", {"endpoint": "/query"}),
        ("rag_retrieval_duration_seconds_count", {}),
        ("rag_generation_duration_seconds_count", {}),
        ("rag_llm_tokens_total", {"direction": "output"}),
    ):
        assert _metric(after, name, **labels) > _metric(before, name, **labels), name
    assert "rag_ingestion_queue_depth" in after
