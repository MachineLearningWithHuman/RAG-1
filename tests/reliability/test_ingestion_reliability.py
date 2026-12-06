"""Ingestion under retries, concurrency and bad input (real PostgreSQL).

The worker is driven on this test's own jobs only; embeddings and
Qdrant writes are faked except where a test needs the real parser.
"""

import asyncio
import uuid
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from sqlalchemy import func, select

from app.api.main import app
from app.database import ingestion_service
from app.database.connection import SessionLocal
from app.database.job_models import IngestionJob
from app.database.models import Document, DocumentVersion
from app.workers.ingestion_worker import process_job
from app.workers.job_claiming import ClaimedJob

REAL_INGEST_FILE = ingestion_service.ingest_file


def _jobs_for_key(key: str) -> int:
    with SessionLocal() as db:
        return db.scalar(
            select(func.count(IngestionJob.id)).where(IngestionJob.idempotency_key == key)
        )


def _claim(job_id, worker_id="reliability-worker") -> ClaimedJob:
    """Claim one specific job the way claim_job() does."""

    with SessionLocal() as db:
        job = db.get(IngestionJob, uuid.UUID(str(job_id)))
        now = datetime.now(timezone.utc)
        job.status = "processing"
        job.worker_id = worker_id
        job.attempts += 1
        job.started_at = now
        job.heartbeat_at = now
        job.lease_expires_at = now + timedelta(minutes=5)
        db.commit()
        return ClaimedJob(
            id=job.id,
            document_id=job.document_id,
            document_version=job.document_version,
            user_id=job.user_id,
            worker_id=worker_id,
            attempt=job.attempts,
        )


# Repeat upload request: existing job is returned -----------------------

def test_duplicate_ingestion_does_not_create_new_job(
    client,
    editor_headers,
    sample_file,
):
    key = f"reliability-test-{uuid.uuid4().hex}"
    headers = {**editor_headers, "Idempotency-Key": key}

    first = client.post("/ingest", headers=headers, files=sample_file)
    second = client.post("/ingest", headers=headers, files=sample_file)

    assert first.status_code == 202
    assert second.status_code == 202
    assert first.json()["job_id"] == second.json()["job_id"]
    assert second.headers["Idempotent-Replayed"] == "true"
    assert _jobs_for_key(key) == 1

    # No second document version was created either.
    with SessionLocal() as db:
        versions = db.scalar(
            select(func.count(DocumentVersion.id)).where(
                DocumentVersion.document_id == uuid.UUID(first.json()["document_id"])
            )
        )
    assert versions == 1


@pytest.mark.asyncio
async def test_concurrent_retries_with_one_key_create_one_job(
    security_data, editor_headers, sample_file
):
    """Five simultaneous retries: the unique index lets exactly one win."""

    key = f"reliability-concurrent-{uuid.uuid4().hex}"
    headers = {**editor_headers, "Idempotency-Key": key}
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        responses = await asyncio.gather(
            *(ac.post("/ingest", headers=headers, files=sample_file) for _ in range(5))
        )

    assert [r.status_code for r in responses] == [202] * 5
    assert len({r.json()["job_id"] for r in responses}) == 1
    assert _jobs_for_key(key) == 1


def test_key_reused_for_a_different_file_is_rejected(client, editor_headers, sample_file):
    key = f"reliability-conflict-{uuid.uuid4().hex}"
    headers = {**editor_headers, "Idempotency-Key": key}

    assert client.post("/ingest", headers=headers, files=sample_file).status_code == 202

    other = {"file": (f"other-{uuid.uuid4().hex[:8]}.txt", b"Different content.", "text/plain")}
    response = client.post("/ingest", headers=headers, files=other)

    assert response.status_code == 422
    assert _jobs_for_key(key) == 1


def test_idempotency_keys_are_scoped_per_user(
    client, editor_headers, tenant_b_headers, sample_file
):
    """The same key from another tenant's user never returns this job."""

    key = f"reliability-shared-{uuid.uuid4().hex}"

    a = client.post("/ingest", headers={**editor_headers, "Idempotency-Key": key}, files=sample_file)
    b = client.post("/ingest", headers={**tenant_b_headers, "Idempotency-Key": key}, files=sample_file)

    assert a.status_code == b.status_code == 202
    assert a.json()["job_id"] != b.json()["job_id"]
    assert "Idempotent-Replayed" not in b.headers


@pytest.mark.parametrize("bad_key", ["", "has space", "x" * 256, "semi;colon"])
def test_malformed_idempotency_key_is_rejected(client, editor_headers, sample_file, bad_key):
    response = client.post(
        "/ingest", headers={**editor_headers, "Idempotency-Key": bad_key}, files=sample_file
    )
    assert response.status_code == 400


# Invalid document: job fails without corrupting the active version -----

def test_invalid_document_fails_without_touching_active_version(
    client, editor_headers, isolated_storage, monkeypatch
):
    filename = f"reliability-active-{uuid.uuid4().hex[:8]}.txt"

    # v1: a valid document, indexed (embedding and Qdrant faked).
    monkeypatch.setattr(
        ingestion_service,
        "ingest_file",
        lambda **kwargs: {"chunks_created": 2, "status": "indexed"},
    )
    v1 = client.post(
        "/ingest",
        headers=editor_headers,
        files={"file": (filename, b"Valid policy text for version one.", "text/plain")},
    ).json()
    assert process_job(_claim(v1["job_id"])) == "completed"

    # v2: same document, whitespace only: passes upload checks, but the
    # REAL parser finds nothing to index.
    monkeypatch.setattr(ingestion_service, "ingest_file", REAL_INGEST_FILE)
    v2 = client.post(
        "/ingest",
        headers=editor_headers,
        files={"file": (filename, b"   \n\n   \t  \n", "text/plain")},
    )
    assert v2.status_code == 202
    v2 = v2.json()
    assert v2["document_id"] == v1["document_id"] and v2["version"] == 2

    assert process_job(_claim(v2["job_id"])) == "failed"

    with SessionLocal() as db:
        job = db.get(IngestionJob, uuid.UUID(v2["job_id"]))
        document = db.get(Document, uuid.UUID(v1["document_id"]))
        versions = {
            v.version: v.status
            for v in db.scalars(
                select(DocumentVersion).where(DocumentVersion.document_id == document.id)
            )
        }

    assert job.status == "failed" and job.attempts == 1  # not retried
    assert document.current_version == 1
    assert document.status == "indexed"
    assert versions == {1: "indexed", 2: "failed"}
