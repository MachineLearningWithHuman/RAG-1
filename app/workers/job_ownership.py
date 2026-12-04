"""Ownership checks and safe job state changes.

A worker may change a job only while it still owns it: same
worker_id, same attempt (fencing token), status processing and an
unexpired lease. Every check locks the job row (FOR UPDATE), so it
serialises with heartbeats and with recovery.
"""

from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from app.database.ingestion_service import JobOwnershipLost
from app.database.job_models import IngestionJob
from app.workers.job_claiming import ClaimedJob

__all__ = [
    "JobFence",
    "JobOwnershipLost",
    "complete_job",
    "fail_job",
    "owned_job",
    "retry_job",
]


def _now() -> datetime:
    return datetime.now(timezone.utc)


def owned_job(db, job_id, worker_id, attempt=None):
    """Lock and return the job if worker_id still owns it, else None.

    Does not commit: the lock lasts until the caller's transaction
    ends.
    """

    conditions = [
        IngestionJob.id == job_id,
        IngestionJob.worker_id == worker_id,
        IngestionJob.status == "processing",
        IngestionJob.lease_expires_at > _now(),
    ]
    if attempt is not None:
        conditions.append(IngestionJob.attempts == attempt)

    return db.execute(
        select(IngestionJob).where(*conditions).with_for_update()
    ).scalar_one_or_none()


def complete_job(db, job_id, worker_id, attempt=None, *, commit=True):
    """Mark the job completed, only if this worker still owns it.

    commit=False lets the caller commit it together with other
    changes (document-version activation).
    """

    job = owned_job(db, job_id, worker_id, attempt)
    if job is None:
        raise JobOwnershipLost("Worker no longer owns this job")

    job.status = "completed"
    job.completed_at = _now()
    job.worker_id = None
    job.lease_expires_at = None
    job.error_message = None

    if commit:
        db.commit()


def fail_job(db, job: ClaimedJob, message: str) -> bool:
    """Mark the job failed. False if ownership was already lost."""

    row = owned_job(db, job.id, job.worker_id, job.attempt)
    if row is None:
        db.rollback()
        return False

    row.status = "failed"
    row.completed_at = _now()
    row.worker_id = None
    row.lease_expires_at = None
    row.error_message = message[:500]
    db.commit()
    return True


def retry_job(db, job: ClaimedJob, delay_seconds: int, message: str) -> bool:
    """Schedule another attempt. False if ownership was already lost."""

    row = owned_job(db, job.id, job.worker_id, job.attempt)
    if row is None:
        db.rollback()
        return False

    row.status = "retrying"
    row.next_attempt_at = _now() + timedelta(seconds=delay_seconds)
    row.worker_id = None
    row.lease_expires_at = None
    row.error_message = message[:500]
    db.commit()
    return True


class JobFence:
    """Passed to DocumentIngestionService.index_version()."""

    def __init__(self, job: ClaimedJob):
        self.job = job

    def check(self, db) -> bool:
        return owned_job(db, self.job.id, self.job.worker_id, self.job.attempt) is not None

    def complete(self, db) -> None:
        complete_job(db, self.job.id, self.job.worker_id, self.job.attempt, commit=False)
