"""Background ingestion worker.

Run from the project root, one terminal per worker (several may run
at once):

    python -m app.workers.ingestion_worker          # run until Ctrl+C
    python -m app.workers.ingestion_worker --once   # drain the queue, exit

Each loop: recover jobs whose lease expired, claim one job, index it
through DocumentIngestionService.index_version() (the same pipeline
the API used synchronously before), record the outcome.

Concurrency and crash safety:
- job_claiming: FOR UPDATE SKIP LOCKED, committed at once, so two
  workers never claim the same job and no transaction is held while
  embeddings are generated.
- heartbeat: renews the lease (lease/3 interval) while processing.
- job_recovery: requeues jobs whose owner stopped renewing, or fails
  them once attempts are used up.
- job_ownership: worker_id + attempt (fencing token) + unexpired lease
  are checked, under a row lock, before the job is completed, failed
  or retried, and in the SAME transaction that activates the document
  version. A stale worker can therefore never activate a version or
  overwrite the new owner's outcome.
"""

import argparse
import logging
import os
import signal
import socket
import threading
import time
import uuid

from prometheus_client import start_http_server

from app.core.config import settings
from app.database.ingestion_service import (
    DocumentIngestionService,
    JobOwnershipLost,
    NonRetryableIngestionError,
)
from app.database.session import SessionLocal
from app.observability.metrics import INGESTION_DURATION, INGESTION_JOBS
from app.workers.heartbeat import LeaseHeartbeat
from app.workers.job_claiming import ClaimedJob, claim_job
from app.workers.job_ownership import JobFence, fail_job, retry_job
from app.workers.job_recovery import recover_expired_jobs

logger = logging.getLogger("rag.ingestion_worker")

MAX_ATTEMPTS = settings.INGESTION_MAX_ATTEMPTS

# Shown to API users; details go to the worker log only.
GENERIC_FAILURE = "Processing failed. Try uploading the document again."
RETRY_MESSAGE = "Temporary failure; the job will be retried."


def new_worker_id() -> str:
    """Unique per process: host, pid and a random suffix."""
    return f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"[:100]


def process_existing_document(job: ClaimedJob, fence: JobFence | None = None) -> dict:
    """Adapter onto the existing ingestion pipeline.

    Uses the version's stored file, its document's tenant (from
    PostgreSQL) and the uploading user as owner. No second ingestion
    implementation. With a fence, the job is completed in the same
    transaction that activates the version.
    """

    return DocumentIngestionService().index_version(
        document_id=job.document_id,
        version=job.document_version,
        owner_user_id=job.user_id,
        fence=fence,
    )


def process_job(job: ClaimedJob) -> str:
    """Run one claimed job. Returns completed / failed / retrying / lost.

    Records rag_ingestion_job_duration_seconds for the whole attempt and
    rag_ingestion_jobs_total{status} for its outcome ("error" if the
    outcome itself could not be recorded, e.g. PostgreSQL went away).
    """

    start = time.perf_counter()
    status = "error"
    try:
        status = _run_job(job)
        return status
    finally:
        INGESTION_DURATION.observe(time.perf_counter() - start)
        INGESTION_JOBS.labels(status=status).inc()


def _run_job(job: ClaimedJob) -> str:

    logger.info(
        "Worker %s processing job %s (document %s v%s, attempt %s/%s)",
        job.worker_id, job.id, job.document_id, job.document_version,
        job.attempt, MAX_ATTEMPTS,
    )

    outcome, error = "completed", None
    result = {}

    with LeaseHeartbeat(job):
        try:
            result = process_existing_document(job, JobFence(job))
        except JobOwnershipLost:
            outcome = "lost"
        except NonRetryableIngestionError as exc:
            outcome, error = "failed", exc
        except Exception as exc:
            logger.exception("Job %s attempt %s failed", job.id, job.attempt)
            outcome, error = "error", exc

    # The heartbeat has stopped; record the outcome only if we still
    # own the job (otherwise recovery or another worker has it).
    if outcome == "lost":
        logger.warning(
            "Job %s: ownership lost; this worker discarded its result", job.id
        )
        return "lost"

    if outcome == "completed":
        # Already marked completed with the version activation.
        logger.info(
            "Job %s completed: %s chunks (%s)",
            job.id, result.get("chunks_created"), result.get("status"),
        )
        return "completed"

    with SessionLocal() as db:
        if outcome == "failed":
            # These messages describe the input ("no extractable text")
            # and are safe to show.
            logger.warning("Job %s failed permanently: %s", job.id, error)
            owned = fail_job(db, job, str(error))
            status = "failed"
        elif job.attempt >= MAX_ATTEMPTS:
            owned = fail_job(db, job, GENERIC_FAILURE)
            status = "failed"
        else:
            delay = settings.INGESTION_RETRY_BASE_SECONDS * 2 ** (job.attempt - 1)
            owned = retry_job(db, job, delay, RETRY_MESSAGE)
            status = "retrying"

    if not owned:
        logger.warning("Job %s: ownership lost before recording %s", job.id, status)
        return "lost"

    return status


def run_once(worker_id: str | None = None) -> int:
    """Recover, then process every job runnable now. Returns the count."""

    worker_id = worker_id or new_worker_id()
    processed = 0

    with SessionLocal() as db:
        recover_expired_jobs(db)

    while True:
        with SessionLocal() as db:
            job = claim_job(db, worker_id)
        if job is None:
            return processed
        process_job(job)
        processed += 1


def run_forever(worker_id: str | None = None) -> None:
    worker_id = worker_id or new_worker_id()
    stopping = threading.Event()

    def request_stop(signum, frame):
        logger.info("Stopping after the current job...")
        stopping.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    logger.info(
        "Ingestion worker %s started (lease %ss, max %s attempts)",
        worker_id, settings.INGESTION_LEASE_SECONDS, MAX_ATTEMPTS,
    )

    while not stopping.is_set():
        job = None
        try:
            with SessionLocal() as db:
                recovered = recover_expired_jobs(db)
            if recovered:
                logger.info("Recovered %s abandoned job(s)", recovered)

            with SessionLocal() as db:
                job = claim_job(db, worker_id)
        except Exception:
            # Database unavailable: wait and try again.
            logger.exception("Could not claim a job")

        if job is None:
            stopping.wait(settings.INGESTION_POLL_SECONDS)
            continue

        process_job(job)

    logger.info("Ingestion worker %s stopped", worker_id)


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG ingestion worker")
    parser.add_argument(
        "--once",
        action="store_true",
        help="recover abandoned jobs, process all runnable jobs, then exit",
    )
    parser.add_argument(
        "--metrics-port",
        type=int,
        default=settings.INGESTION_WORKER_METRICS_PORT,
        help="serve this worker's Prometheus metrics on this port "
             "(default: INGESTION_WORKER_METRICS_PORT; unset = off)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.metrics_port:
        # Metrics are per process: give every worker its own port.
        start_http_server(
            args.metrics_port, addr=settings.INGESTION_WORKER_METRICS_HOST
        )
        logger.info(
            "Worker metrics on http://%s:%s/metrics",
            settings.INGESTION_WORKER_METRICS_HOST, args.metrics_port,
        )

    if args.once:
        count = run_once()
        logger.info("Processed %s job(s)", count)
    else:
        run_forever()


if __name__ == "__main__":
    main()
