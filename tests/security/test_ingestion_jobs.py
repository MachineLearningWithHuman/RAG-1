"""Background ingestion: submit (202), job status, worker state machine.

Real PostgreSQL rows and the real API, auth, tenant checks and worker
logic. Only ingest_file (Ollama embeddings + Qdrant writes) is
replaced, and uploads go to a temporary directory. The worker is
driven on this test's own jobs only, so real queued jobs are never
touched.
"""

import dataclasses
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from app.core import storage
from app.database import ingestion_service
from app.database.connection import SessionLocal
from app.database.job_models import IngestionJob
from app.database.models import Document, DocumentVersion
from app.workers import ingestion_worker
from app.workers.ingestion_worker import process_job
from app.workers.job_claiming import ClaimedJob, claim_job
from app.workers.job_recovery import recover_expired_jobs

WORKER = "pytest-worker"


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(
        storage,
        "settings",
        dataclasses.replace(storage.settings, UPLOAD_STORAGE_DIR=str(tmp_path)),
    )
    # Never touch the real Qdrant collection from these tests.
    monkeypatch.setattr(
        ingestion_service.DocumentIngestionService,
        "_cleanup_qdrant_version",
        lambda self, document_id, version: None,
    )
    return tmp_path


@pytest.fixture
def fake_index(monkeypatch):
    """Replace ingest_file; set .error to make it raise."""

    class Fake:
        error = None
        calls = []

        def __call__(self, file_path, document_id, version, tenant_id, owner_user_id):
            self.calls.append((file_path, document_id, version, tenant_id))
            if self.error:
                raise self.error
            return {"chunks_created": 3, "status": "indexed"}

    fake = Fake()
    monkeypatch.setattr(ingestion_service, "ingest_file", fake)
    return fake


def _submit(client, headers, filename=None, content=b"Inventory policy text."):
    filename = filename or f"jobtest-{uuid.uuid4().hex[:8]}.txt"
    response = client.post(
        "/ingest",
        files={"file": (filename, content, "text/plain")},
        headers=headers,
    )
    return response, filename


def _claim(job_id, worker_id=WORKER) -> ClaimedJob:
    """Claim one specific job exactly as claim_job() would.

    (claim_job takes the oldest runnable job; tests target their own.)
    """

    with SessionLocal() as db:
        job = db.get(IngestionJob, uuid.UUID(job_id))
        now = datetime.now(timezone.utc)
        job.status = "processing"
        job.worker_id = worker_id
        job.attempts += 1
        job.started_at = job.started_at or now
        job.heartbeat_at = now
        job.lease_expires_at = now + timedelta(minutes=5)
        job.next_attempt_at = None
        db.commit()
        return ClaimedJob(
            id=job.id,
            document_id=job.document_id,
            document_version=job.document_version,
            user_id=job.user_id,
            worker_id=worker_id,
            attempt=job.attempts,
        )


def _job(job_id) -> IngestionJob:
    with SessionLocal() as db:
        return db.get(IngestionJob, uuid.UUID(job_id))


def _document(document_id) -> Document:
    with SessionLocal() as db:
        return db.get(Document, uuid.UUID(document_id))


# --- Submission --------------------------------------------------------

def test_submit_returns_202_and_stores_file(client, editor_headers, isolated_storage):
    response, filename = _submit(client, editor_headers)

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "queued"
    assert body["message"] == "Document submitted for processing"

    job = _job(body["job_id"])
    assert job.status == "queued"
    assert str(job.document_id) == body["document_id"]

    document = _document(body["document_id"])
    assert document.status == "pending"
    assert document.current_version == 0  # nothing active yet

    with SessionLocal() as db:
        version = db.query(DocumentVersion).filter_by(
            document_id=document.id, version=body["version"]
        ).one()
    stored = storage.from_relative(version.storage_path)
    assert stored.is_file() and stored.name == filename
    assert isolated_storage in stored.parents


def test_viewer_cannot_submit(client, viewer_headers):
    response, _ = _submit(client, viewer_headers)
    assert response.status_code == 403


def test_invalid_upload_creates_no_job(client, editor_headers, isolated_storage):
    response, _ = _submit(client, editor_headers, filename="evil.exe")
    assert response.status_code == 400
    assert not any(isolated_storage.rglob("*"))


# --- Job status --------------------------------------------------------

def test_job_status_visible_in_own_tenant(client, editor_headers, viewer_headers):
    response, _ = _submit(client, editor_headers)
    job_id = response.json()["job_id"]

    # Any role in the same tenant may read it.
    status = client.get(f"/ingestion-jobs/{job_id}", headers=viewer_headers)
    assert status.status_code == 200
    assert status.json()["status"] == "queued"
    assert status.json()["attempts"] == 0


def test_job_status_hidden_from_other_tenant(client, editor_headers, tenant_b_headers):
    response, _ = _submit(client, editor_headers)
    job_id = response.json()["job_id"]

    other = client.get(f"/ingestion-jobs/{job_id}", headers=tenant_b_headers)
    assert other.status_code == 404


@pytest.mark.parametrize("bad_id", ["not-a-uuid", str(uuid.uuid4()), "1%20OR%201=1"])
def test_job_status_unknown_or_malformed_is_404(client, viewer_headers, bad_id):
    response = client.get(f"/ingestion-jobs/{bad_id}", headers=viewer_headers)
    assert response.status_code == 404


# --- Worker ------------------------------------------------------------

def test_worker_completes_job_and_activates_version(client, editor_headers, fake_index, security_data):
    response, _ = _submit(client, editor_headers)
    body = response.json()

    assert process_job(_claim(body["job_id"])) == "completed"

    job = _job(body["job_id"])
    assert job.status == "completed" and job.completed_at is not None
    assert job.lease_expires_at is None and job.error_message is None

    document = _document(body["document_id"])
    assert document.status == "indexed"
    assert document.current_version == body["version"]
    assert document.chunk_count == 3

    # Tenant came from PostgreSQL, not from the file.
    assert fake_index.calls[-1][3] == security_data["tenant_a_id"]


def test_transient_error_retries_then_fails(client, editor_headers, fake_index):
    fake_index.error = ConnectionError("Ollama unreachable")
    response, _ = _submit(client, editor_headers)
    job_id = response.json()["job_id"]

    assert process_job(_claim(job_id)) == "retrying"
    job = _job(job_id)
    assert job.status == "retrying" and job.next_attempt_at is not None
    assert "Ollama" not in (job.error_message or "")  # no internals exposed

    for _ in range(ingestion_worker.MAX_ATTEMPTS - 1):
        outcome = process_job(_claim(job_id))

    assert outcome == "failed"
    job = _job(job_id)
    assert job.status == "failed"
    assert job.attempts == ingestion_worker.MAX_ATTEMPTS
    assert job.error_message == ingestion_worker.GENERIC_FAILURE
    assert _document(str(job.document_id)).status == "failed"


def test_unusable_input_fails_without_retry(client, editor_headers, fake_index):
    fake_index.error = ValueError("No extractable text was found in the document.")
    response, _ = _submit(client, editor_headers)
    job_id = response.json()["job_id"]

    assert process_job(_claim(job_id)) == "failed"
    job = _job(job_id)
    assert job.attempts == 1
    assert job.error_message == "No extractable text was found in the document."


def test_failed_new_version_keeps_old_version_active(client, editor_headers, fake_index):
    first, filename = _submit(client, editor_headers, content=b"Version one.")
    assert process_job(_claim(first.json()["job_id"])) == "completed"

    fake_index.error = ValueError("No extractable text was found in the document.")
    second, _ = _submit(client, editor_headers, filename=filename, content=b"Version two.")
    assert second.json()["document_id"] == first.json()["document_id"]
    assert process_job(_claim(second.json()["job_id"])) == "failed"

    document = _document(first.json()["document_id"])
    assert document.status == "indexed"
    assert document.current_version == first.json()["version"]


def test_older_version_never_replaces_newer(client, editor_headers, fake_index):
    v1, filename = _submit(client, editor_headers, content=b"Version one.")
    v2, _ = _submit(client, editor_headers, filename=filename, content=b"Version two.")

    # The newer version finishes first.
    assert process_job(_claim(v2.json()["job_id"])) == "completed"
    assert process_job(_claim(v1.json()["job_id"])) == "completed"

    document = _document(v1.json()["document_id"])
    assert document.current_version == v2.json()["version"]

    with SessionLocal() as db:
        older = db.query(DocumentVersion).filter_by(
            document_id=document.id, version=v1.json()["version"]
        ).one()
    assert older.status == "superseded"


def test_expired_lease_is_recovered_and_reclaimed(client, editor_headers):
    response, _ = _submit(client, editor_headers)
    job_id = response.json()["job_id"]

    # Simulate a worker that crashed mid-job long ago.
    with SessionLocal() as db:
        job = db.get(IngestionJob, uuid.UUID(job_id))
        job.status = "processing"
        job.worker_id = "crashed-worker"
        job.attempts = 1
        job.created_at = datetime(2000, 1, 1, tzinfo=timezone.utc)  # oldest
        job.lease_expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        db.commit()

    with SessionLocal() as db:
        assert recover_expired_jobs(db) >= 1
    assert _job(job_id).status == "queued"

    with SessionLocal() as db:
        claimed = claim_job(db, "rescuer")

    assert claimed is not None and str(claimed.id) == job_id
    assert claimed.attempt == 2 and claimed.worker_id == "rescuer"
    job = _job(job_id)
    assert job.status == "processing" and job.worker_id == "rescuer"
    assert job.lease_expires_at > datetime.now(timezone.utc)


def test_stale_worker_cannot_activate_after_takeover(client, editor_headers, fake_index):
    """Worker A stalls past its lease; B takes over. A's late result is
    discarded: it cannot activate the version or complete the job."""

    response, _ = _submit(client, editor_headers)
    body = response.json()

    stale = _claim(body["job_id"], worker_id="worker-a")

    # A's lease expires; recovery requeues; worker B claims it.
    with SessionLocal() as db:
        job = db.get(IngestionJob, uuid.UUID(body["job_id"]))
        job.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        db.commit()
    with SessionLocal() as db:
        recover_expired_jobs(db)
    fresh = _claim(body["job_id"], worker_id="worker-b")

    # A finally finishes its (slow) indexing.
    assert process_job(stale) == "lost"
    job = _job(body["job_id"])
    assert job.status == "processing" and job.worker_id == "worker-b"
    assert _document(body["document_id"]).current_version == 0  # not activated

    # B, the real owner, completes and activates.
    assert process_job(fresh) == "completed"
    assert _job(body["job_id"]).status == "completed"
    assert _document(body["document_id"]).current_version == body["version"]


def test_delete_document_removes_jobs_and_files(client, editor_headers, isolated_storage, fake_index):
    response, _ = _submit(client, editor_headers)
    body = response.json()
    assert any(isolated_storage.rglob("*.txt"))

    deleted = client.delete(f"/documents/{body['document_id']}", headers=editor_headers)
    assert deleted.status_code == 200

    assert _job(body["job_id"]) is None
    assert not any(isolated_storage.rglob("*.txt"))


def test_worker_imports_resolve_in_a_fresh_process():
    """The worker runs as its own process with only its own imports.

    pytest has already imported every model, which once hid a
    NoReferencedTableError that crashed the real worker on its first
    claim. Check in a clean interpreter.
    """

    import subprocess
    import sys

    code = (
        "import app.workers.ingestion_worker\n"
        "from sqlalchemy.orm import configure_mappers\n"
        "from app.database.connection import Base\n"
        "configure_mappers()\n"
        "for table in ('ingestion_jobs', 'documents', 'document_versions'):\n"
        "    for fk in Base.metadata.tables[table].foreign_keys:\n"
        "        fk.column\n"
    )
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-2000:]
