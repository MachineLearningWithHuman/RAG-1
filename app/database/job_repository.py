"""Ingestion job persistence. Reads are always tenant-scoped."""

import uuid

from app.database.job_models import IngestionJob


def create_job(
    db,
    tenant_id,
    user_id,
    document_id,
    document_version: int,
    *,
    commit: bool = True,
    idempotency_key: str | None = None,
    request_fingerprint: str | None = None,
):
    """Queue a job for one document version.

    commit=False lets the caller create the document version and the
    job in a single transaction, so neither can exist without the
    other.
    """

    job = IngestionJob(
        tenant_id=uuid.UUID(str(tenant_id)),
        user_id=uuid.UUID(str(user_id)),
        document_id=uuid.UUID(str(document_id)),
        document_version=document_version,
        status="queued",
        idempotency_key=idempotency_key,
        request_fingerprint=request_fingerprint,
    )

    db.add(job)

    if commit:
        db.commit()
        db.refresh(job)
    else:
        db.flush()

    return job


def get_job(db, job_id, tenant_id):
    """The job if it exists in this tenant, otherwise None.

    Malformed IDs return None (a 404 for the caller), never an error.
    """

    try:
        job_uuid = uuid.UUID(str(job_id))
        tenant_uuid = uuid.UUID(str(tenant_id))
    except ValueError:
        return None

    return (
        db.query(IngestionJob)
        .filter(
            IngestionJob.id == job_uuid,
            IngestionJob.tenant_id == tenant_uuid,
        )
        .first()
    )


def find_job_by_idempotency_key(db, tenant_id, user_id, idempotency_key):
    """The job this user already created with this key, or None.

    Scoped to tenant AND user: a key never reaches another user's job.
    """

    return (
        db.query(IngestionJob)
        .filter(
            IngestionJob.tenant_id == uuid.UUID(str(tenant_id)),
            IngestionJob.user_id == uuid.UUID(str(user_id)),
            IngestionJob.idempotency_key == idempotency_key,
        )
        .first()
    )
