"""Interrupt a worker: a REAL worker process is killed mid-job.

A child process owns a job and renews its lease with the production
LeaseHeartbeat. The test checks the lease outlives its first expiry
while the heartbeat runs, then kills the process (TerminateProcess on
Windows, SIGKILL elsewhere: no cleanup, like a crash or power loss)
and checks that the expired lease is recovered, that the dead
worker's completion is fenced off, and that another worker can take
the job over.

Lease = 3 s in the child (heartbeat every 1 s), so this takes ~15 s.
Note: an ingestion worker running against the same database may also
recover this job; the assertions accept that.
"""

import os
import subprocess
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import delete

from app.database.connection import SessionLocal
from app.database.job_models import IngestionJob
from app.database.models import Document
from app.workers.job_ownership import JobOwnershipLost, complete_job
from app.workers.job_recovery import recover_expired_jobs

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEASE_SECONDS = 3
DEAD_WORKER = f"crash-test-{uuid.uuid4().hex[:8]}"

CHILD = """
import sys, time, uuid
from app.workers.heartbeat import LeaseHeartbeat
from app.workers.job_claiming import ClaimedJob

job = ClaimedJob(
    id=uuid.UUID(sys.argv[1]),
    document_id=uuid.UUID(sys.argv[2]),
    document_version=1,
    user_id=uuid.UUID(sys.argv[3]),
    worker_id=sys.argv[4],
    attempt=1,
)
print("imported", flush=True)
sys.stdin.readline()  # the test starts the lease clock now
with LeaseHeartbeat(job):
    print("processing", flush=True)
    time.sleep(600)  # "embedding a very large document"
"""


def _now():
    return datetime.now(timezone.utc)


def _job(job_id) -> IngestionJob:
    with SessionLocal() as db:
        return db.get(IngestionJob, job_id)


@pytest.fixture
def owned_job(security_data):
    """A processing job owned by DEAD_WORKER, attempt 1, short lease."""

    tenant_id = uuid.UUID(security_data["tenant_a_id"])
    user_id = uuid.UUID(security_data["a_admin_id"])

    with SessionLocal() as db:
        document = Document(
            tenant_id=tenant_id,
            owner_user_id=user_id,
            filename=f"crash-test-{uuid.uuid4().hex[:8]}.txt",
            document_hash="0" * 64,
            file_type="txt",
            current_version=0,
            status="processing",
            chunk_count=0,
        )
        db.add(document)
        db.flush()
        job = IngestionJob(
            tenant_id=tenant_id,
            user_id=user_id,
            document_id=document.id,
            document_version=1,
            status="processing",
            attempts=1,
            worker_id=DEAD_WORKER,
            started_at=_now(),
            heartbeat_at=_now(),
            lease_expires_at=_now() + timedelta(seconds=LEASE_SECONDS),
        )
        db.add(job)
        db.commit()
        ids = (job.id, document.id, user_id)

    yield ids

    with SessionLocal() as db:
        db.execute(delete(Document).where(Document.id == ids[1]))  # job cascades
        db.commit()


@pytest.mark.timeout(90)
def test_killed_worker_job_is_recovered_and_fenced(owned_job):
    job_id, document_id, user_id = owned_job

    env = {**os.environ, "INGESTION_LEASE_SECONDS": str(LEASE_SECONDS)}
    child = subprocess.Popen(
        [sys.executable, "-c", CHILD, str(job_id), str(document_id), str(user_id), DEAD_WORKER],
        cwd=PROJECT_ROOT,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )

    try:
        # Python start-up can take longer than the lease itself, so the
        # lease starts only once the child is ready to heartbeat.
        assert child.stdout.readline().strip() == "imported"
        with SessionLocal() as db:
            job = db.get(IngestionJob, job_id)
            job.lease_expires_at = _now() + timedelta(seconds=LEASE_SECONDS)
            db.commit()
            first_lease = job.lease_expires_at
        child.stdin.write("go\n")
        child.stdin.flush()
        assert child.stdout.readline().strip() == "processing"

        # 1. Alive: the heartbeat keeps the lease past its first expiry,
        #    and recovery leaves the job alone.
        time.sleep(LEASE_SECONDS + 2)
        alive = _job(job_id)
        assert alive.lease_expires_at > first_lease
        assert alive.lease_expires_at > _now()
        with SessionLocal() as db:
            recover_expired_jobs(db)
        assert _job(job_id).status == "processing"
        assert _job(job_id).worker_id == DEAD_WORKER

    finally:
        # 2. Crash: no shutdown handlers, no final heartbeat.
        child.kill()
        child.wait(timeout=10)

    # 3. The lease runs out and recovery requeues the job.
    deadline = time.monotonic() + LEASE_SECONDS * 4
    while _job(job_id).lease_expires_at and _job(job_id).lease_expires_at > _now():
        assert time.monotonic() < deadline, "lease was renewed after the kill"
        time.sleep(0.5)

    with SessionLocal() as db:
        recover_expired_jobs(db)

    recovered = _job(job_id)
    assert recovered.status in ("queued", "processing")  # another worker may have it
    assert recovered.worker_id != DEAD_WORKER
    assert recovered.attempts <= 2

    # 4. The dead worker's attempt can never complete the job now.
    with SessionLocal() as db, pytest.raises(JobOwnershipLost):
        complete_job(db, job_id, DEAD_WORKER, attempt=1)
