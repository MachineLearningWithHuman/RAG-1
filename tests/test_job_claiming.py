"""Job claiming, leases, heartbeats and recovery against real PostgreSQL.

Uses real rows and real row locks (no mocks): its own tenant, user and
document, deleted afterwards. Test jobs are dated in the year 2000 so
they are always the oldest and are claimed before any real job.
Skipped when PostgreSQL is not reachable.
"""

import threading
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import delete, select, text

from app.database.connection import SessionLocal, engine

try:
    with engine.connect() as _connection:
        _connection.execute(text("SELECT 1"))
except Exception:
    pytest.skip("PostgreSQL is not reachable", allow_module_level=True)

from app.core.config import settings  # noqa: E402
from app.database.auth_models import Tenant, User  # noqa: E402
from app.database.job_models import IngestionJob  # noqa: E402
from app.database.models import Document  # noqa: E402
from app.workers.heartbeat import update_heartbeat  # noqa: E402
from app.workers.job_claiming import claim_job  # noqa: E402
from app.workers.job_ownership import JobOwnershipLost, complete_job  # noqa: E402
from app.workers.job_recovery import recover_expired_jobs  # noqa: E402

EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)


def _now():
    return datetime.now(timezone.utc)


@pytest.fixture(scope="module")
def owner():
    """A tenant, user and document that the test jobs hang off."""

    suffix = uuid.uuid4().hex[:8]
    with SessionLocal() as db:
        tenant = Tenant(name=f"claimtest-{suffix}", slug=f"claimtest-{suffix}", is_active=True)
        db.add(tenant)
        db.flush()
        user = User(
            tenant_id=tenant.id,
            email=f"claimtest-{suffix}@example.com",
            password_hash="not-a-real-hash",
            role="editor",
            is_active=True,
        )
        db.add(user)
        db.flush()
        document = Document(
            tenant_id=tenant.id,
            owner_user_id=user.id,
            filename="claimtest.txt",
            document_hash="0" * 64,
            file_type="txt",
            current_version=0,
            status="pending",
            chunk_count=0,
        )
        db.add(document)
        db.commit()
        ids = {"tenant": tenant.id, "user": user.id, "document": document.id}

    yield ids

    with SessionLocal() as db:
        db.execute(delete(Document).where(Document.id == ids["document"]))  # jobs cascade
        db.execute(delete(User).where(User.id == ids["user"]))
        db.execute(delete(Tenant).where(Tenant.id == ids["tenant"]))
        db.commit()


@pytest.fixture
def make_job(owner):
    """Create a job; every job made by a test is deleted afterwards."""

    created = []

    def make(status="queued", attempts=0, worker_id=None, lease=None, age_seconds=0):
        with SessionLocal() as db:
            job = IngestionJob(
                tenant_id=owner["tenant"],
                user_id=owner["user"],
                document_id=owner["document"],
                document_version=1,
                status=status,
                attempts=attempts,
                worker_id=worker_id,
                lease_expires_at=lease,
                created_at=EPOCH + timedelta(seconds=age_seconds),
            )
            db.add(job)
            db.commit()
            created.append(job.id)
            return job.id

    yield make

    with SessionLocal() as db:
        db.execute(delete(IngestionJob).where(IngestionJob.id.in_(created)))
        db.commit()


def _job(job_id) -> IngestionJob:
    with SessionLocal() as db:
        return db.get(IngestionJob, job_id)


def _claim(worker_id):
    with SessionLocal() as db:
        return claim_job(db, worker_id)


# 1. Two workers claim two different queued jobs ----------------------

def test_two_workers_claim_different_jobs(make_job):
    first = make_job(age_seconds=0)
    second = make_job(age_seconds=1)

    a = _claim("worker-a")
    b = _claim("worker-b")

    assert {a.id, b.id} == {first, second}
    assert _job(a.id).worker_id == "worker-a"
    assert _job(b.id).worker_id == "worker-b"


def test_skip_locked_claims_another_job_while_one_is_locked(make_job):
    """A row locked by one worker's in-flight claim is skipped, not waited on."""

    first = make_job(age_seconds=0)
    second = make_job(age_seconds=1)

    with SessionLocal() as locker:
        # Worker A is mid-claim: it holds the lock on the oldest job.
        locked_id = locker.execute(
            select(IngestionJob.id)
            .where(IngestionJob.id == first)
            .with_for_update()
        ).scalar_one()
        assert locked_id == first

        b = _claim("worker-b")  # must not block, must not take `first`
        assert b is not None and b.id == second

        locker.rollback()

    assert _job(first).status == "queued"  # untouched while locked


def test_parallel_claims_never_duplicate(make_job):
    jobs = {make_job(age_seconds=i) for i in range(4)}
    claimed, errors = [], []
    barrier = threading.Barrier(6)

    def worker(n):
        try:
            barrier.wait(timeout=10)
            job = _claim(f"worker-{n}")
            if job is not None and job.id in jobs:
                claimed.append(job.id)
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert not errors
    assert len(claimed) == len(set(claimed)) == 4  # each job exactly once


# 2. A worker cannot claim an already-processing job -------------------

def test_processing_job_is_not_claimable(make_job):
    busy = make_job(
        status="processing",
        attempts=1,
        worker_id="worker-a",
        lease=_now() + timedelta(minutes=5),
    )

    claimed = _claim("worker-b")

    assert claimed is None or claimed.id != busy
    assert _job(busy).worker_id == "worker-a"


# 3. An expired lease can be recovered ---------------------------------

def test_expired_lease_is_recovered_then_claimable(make_job):
    abandoned = make_job(
        status="processing",
        attempts=1,
        worker_id="crashed-worker",
        lease=_now() - timedelta(seconds=1),
    )

    with SessionLocal() as db:
        assert recover_expired_jobs(db) >= 1

    job = _job(abandoned)
    assert job.status == "queued"
    assert job.worker_id is None and job.lease_expires_at is None

    claimed = _claim("rescuer")
    assert claimed.id == abandoned and claimed.attempt == 2


def test_live_lease_is_not_recovered(make_job):
    alive = make_job(
        status="processing",
        attempts=1,
        worker_id="worker-a",
        lease=_now() + timedelta(minutes=5),
    )

    with SessionLocal() as db:
        recover_expired_jobs(db)

    assert _job(alive).status == "processing"


def test_recovery_skips_a_job_being_renewed(make_job):
    """Recovery must not requeue a job while its heartbeat holds the row."""

    job_id = make_job(
        status="processing",
        attempts=1,
        worker_id="worker-a",
        lease=_now() - timedelta(seconds=1),  # just expired...
    )

    with SessionLocal() as heartbeat_db:
        # ...but its owner is renewing it right now (row locked).
        heartbeat_db.execute(
            select(IngestionJob).where(IngestionJob.id == job_id).with_for_update()
        ).scalar_one()

        with SessionLocal() as db:
            recover_expired_jobs(db)

        assert _job(job_id).status == "processing"  # skipped, not requeued
        heartbeat_db.rollback()


# 4. A job at the retry limit becomes failed ---------------------------

def test_job_at_retry_limit_fails_on_recovery(make_job):
    exhausted = make_job(
        status="processing",
        attempts=settings.INGESTION_MAX_ATTEMPTS,
        worker_id="crashed-worker",
        lease=_now() - timedelta(seconds=1),
    )

    with SessionLocal() as db:
        recover_expired_jobs(db)

    job = _job(exhausted)
    assert job.status == "failed"
    assert job.completed_at is not None
    assert job.error_message  # user-safe message recorded
    assert _claim("worker-b") is None or _claim("worker-b").id != exhausted


# 5. A worker whose lease has expired cannot complete the job ----------

def test_expired_lease_cannot_complete(make_job):
    job_id = make_job()
    claimed = _claim("worker-a")
    assert claimed.id == job_id

    with SessionLocal() as db:
        job = db.get(IngestionJob, job_id)
        job.lease_expires_at = _now() - timedelta(seconds=1)
        db.commit()

    with SessionLocal() as db, pytest.raises(JobOwnershipLost):
        complete_job(db, job_id, "worker-a", claimed.attempt)

    assert _job(job_id).status == "processing"


def test_other_worker_cannot_complete(make_job):
    job_id = make_job()
    claimed = _claim("worker-a")

    with SessionLocal() as db, pytest.raises(JobOwnershipLost):
        complete_job(db, job_id, "worker-b", claimed.attempt)


def test_stale_attempt_cannot_complete_after_takeover(make_job):
    """Fencing: same worker id, older attempt (e.g. a restarted process)."""

    job_id = make_job()
    first = _claim("worker-a")

    with SessionLocal() as db:
        job = db.get(IngestionJob, job_id)
        job.lease_expires_at = _now() - timedelta(seconds=1)
        db.commit()
    with SessionLocal() as db:
        recover_expired_jobs(db)
    second = _claim("worker-a")  # same id, attempt 2

    with SessionLocal() as db, pytest.raises(JobOwnershipLost):
        complete_job(db, job_id, "worker-a", first.attempt)

    with SessionLocal() as db:
        complete_job(db, job_id, "worker-a", second.attempt)
    assert _job(job_id).status == "completed"


# Heartbeats ------------------------------------------------------------

def test_heartbeat_renews_owned_lease(make_job):
    job_id = make_job()
    claimed = _claim("worker-a")
    before = _job(job_id).lease_expires_at

    with SessionLocal() as db:
        assert update_heartbeat(db, job_id, "worker-a", claimed.attempt)

    job = _job(job_id)
    assert job.lease_expires_at >= before
    assert job.heartbeat_at is not None


def test_heartbeat_refused_after_expiry_or_takeover(make_job):
    job_id = make_job()
    claimed = _claim("worker-a")

    with SessionLocal() as db:
        assert not update_heartbeat(db, job_id, "worker-b", claimed.attempt)

    with SessionLocal() as db:
        job = db.get(IngestionJob, job_id)
        job.lease_expires_at = _now() - timedelta(seconds=1)
        db.commit()

    with SessionLocal() as db:
        # A late heartbeat cannot revive an expired lease.
        assert not update_heartbeat(db, job_id, "worker-a", claimed.attempt)
