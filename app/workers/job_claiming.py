"""Atomic job claiming.

SELECT ... FOR UPDATE SKIP LOCKED lets concurrent workers claim
different jobs without waiting on each other's row locks: a row
another worker is claiming is simply skipped. The claim is committed
at once, so no transaction stays open while the job is processed.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import and_, or_, select

from app.core.config import settings
from app.database.job_models import IngestionJob


def lease_seconds() -> int:
    return settings.INGESTION_LEASE_SECONDS


@dataclass(frozen=True)
class ClaimedJob:
    """What a worker knows about a job it claimed.

    attempt is the fencing token: the worker owns the job only while
    the row still has this worker_id AND this attempts value.
    """

    id: uuid.UUID
    document_id: uuid.UUID
    document_version: int
    user_id: uuid.UUID
    worker_id: str
    attempt: int


def claim_job(db, worker_id: str) -> ClaimedJob | None:
    """Claim the oldest runnable job for worker_id and commit.

    Runnable: queued, or retrying whose back-off has passed. Jobs left
    in processing by a dead worker are returned to the queue by
    job_recovery.recover_expired_jobs(), not claimed here.
    """

    now = datetime.now(timezone.utc)

    job = db.execute(
        select(IngestionJob)
        .where(
            or_(
                IngestionJob.status == "queued",
                and_(
                    IngestionJob.status == "retrying",
                    IngestionJob.next_attempt_at <= now,
                ),
            )
        )
        .order_by(IngestionJob.created_at)
        .with_for_update(skip_locked=True)
        .limit(1)
    ).scalar_one_or_none()

    if job is None:
        db.rollback()
        return None

    job.status = "processing"
    job.worker_id = worker_id
    job.heartbeat_at = now
    job.lease_expires_at = now + timedelta(seconds=lease_seconds())
    job.started_at = job.started_at or now
    job.next_attempt_at = None
    job.error_message = None
    job.attempts += 1

    claimed = ClaimedJob(
        id=job.id,
        document_id=job.document_id,
        document_version=job.document_version,
        user_id=job.user_id,
        worker_id=worker_id,
        attempt=job.attempts,
    )

    # Commit releases the row lock; the lease now protects the job.
    db.commit()
    return claimed
