"""Recovery of jobs abandoned by a crashed or stalled worker."""

import logging
from datetime import datetime, timezone

from app.core.config import settings
from app.database.job_models import IngestionJob

logger = logging.getLogger("rag.ingestion_worker")

LEASE_EXPIRED_MESSAGE = "Processing did not finish after several attempts."


def recover_expired_jobs(db) -> int:
    """Requeue (or fail) processing jobs whose lease has expired.

    SKIP LOCKED: a row being renewed by a heartbeat (or checked by its
    owner) is locked and skipped, so a live job is never requeued in
    the middle of a renewal; if its lease has really expired, the next
    run picks it up. Clearing worker_id and the lease ends the old
    owner's ownership: its heartbeat, completion and activation will
    all be refused. Commits.
    """

    now = datetime.now(timezone.utc)

    expired_jobs = (
        db.query(IngestionJob)
        .filter(
            IngestionJob.status == "processing",
            IngestionJob.lease_expires_at < now,
        )
        .with_for_update(skip_locked=True)
        .all()
    )

    recovered = 0

    for job in expired_jobs:
        logger.warning(
            "Recovering job %s from worker %s (lease expired at %s)",
            job.id, job.worker_id, job.lease_expires_at,
        )

        job.worker_id = None
        job.lease_expires_at = None

        if job.attempts < settings.INGESTION_MAX_ATTEMPTS:
            job.status = "queued"
        else:
            job.status = "failed"
            job.completed_at = now
            # User-safe wording; the worker log has the details.
            job.error_message = LEASE_EXPIRED_MESSAGE

        recovered += 1

    db.commit()
    return recovered
