"""Gauges computed from shared state at scrape time.

Queue depth is counted in PostgreSQL, so it describes the whole worker
fleet whichever process reports it. Only the API's /metrics sets it:
if every worker also set it, summing the series across instances would
count the queue several times.
"""

from sqlalchemy import func

from app.core.dependency_status import dependency_registry
from app.database.job_models import IngestionJob
from app.observability.metrics import DEPENDENCY_UP, QUEUE_DEPTH

QUEUE_STATES = ("queued", "retrying", "processing")


def update_queue_depth(db) -> dict:
    """Set rag_ingestion_queue_depth{status} from one GROUP BY query."""

    rows = (
        db.query(IngestionJob.status, func.count(IngestionJob.id))
        .filter(IngestionJob.status.in_(QUEUE_STATES))
        .group_by(IngestionJob.status)
        .all()
    )
    counts = {state: 0 for state in QUEUE_STATES}
    counts.update({state: count for state, count in rows})

    for state, count in counts.items():
        QUEUE_DEPTH.labels(status=state).set(count)

    return counts


def update_dependency_gauges() -> None:
    """Mirror the dependency registry into rag_dependency_up."""

    for name, status in dependency_registry.snapshot().items():
        DEPENDENCY_UP.labels(dependency=name).set(1 if status["available"] else 0)
