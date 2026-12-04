"""Worker heartbeats: keep renewing the lease while a job runs."""

import logging
import threading
from datetime import datetime, timedelta, timezone

from app.database.session import SessionLocal
from app.workers.job_claiming import ClaimedJob, lease_seconds
from app.workers.job_ownership import owned_job

logger = logging.getLogger("rag.ingestion_worker")


def update_heartbeat(db, job_id, worker_id, attempt=None) -> bool:
    """Extend the lease if worker_id still owns the job.

    Ownership includes an unexpired lease: once a lease has expired the
    job may already be requeued, so a late heartbeat cannot revive it.
    The row lock serialises this with recovery, so recovery cannot
    requeue a job in the middle of a renewal.
    """

    job = owned_job(db, job_id, worker_id, attempt)
    if job is None:
        db.rollback()
        return False

    now = datetime.now(timezone.utc)
    job.heartbeat_at = now
    job.lease_expires_at = now + timedelta(seconds=lease_seconds())
    db.commit()
    return True


class LeaseHeartbeat:
    """Renews a claimed job's lease from a background thread.

    Sets `lost` when a renewal finds the job no longer owned; the
    worker then stops and the fence keeps it from activating anything.
    """

    def __init__(self, job: ClaimedJob):
        self.job = job
        self.lost = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name=f"heartbeat-{job.id}",
            daemon=True,
        )

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc_info):
        self._stop.set()
        self._thread.join(timeout=10)

    def _run(self):
        # Renew three times per lease, so one slow renewal is harmless.
        interval = max(1, lease_seconds() // 3)

        while not self._stop.wait(interval):
            try:
                with SessionLocal() as db:
                    renewed = update_heartbeat(
                        db, self.job.id, self.job.worker_id, self.job.attempt
                    )
            except Exception:
                # Transient DB error: try again next interval. If it
                # persists the lease expires and the fence takes over.
                logger.exception("Heartbeat failed for job %s", self.job.id)
                continue

            if not renewed:
                logger.warning(
                    "Lost ownership of job %s (lease expired or job taken over)",
                    self.job.id,
                )
                self.lost.set()
                return
