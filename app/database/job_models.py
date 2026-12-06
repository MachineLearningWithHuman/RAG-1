"""Background ingestion jobs.

Job status (this table) is separate from the document lifecycle
(documents / document_versions): a job can fail while an older
document version stays active and searchable.

    queued      waiting for a worker
    processing  claimed by a worker (lease_expires_at is set)
    completed   successfully indexed
    failed      gave up (non-retryable error or attempts exhausted)
    retrying    waiting until next_attempt_at for another attempt
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, ForeignKey, Index, Integer, String, Text, text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.database.connection import Base

# Register the tables this model's foreign keys point at. Without
# these, a process that imports only this module (the worker) fails
# with NoReferencedTableError on its first flush.
import app.database.auth_models  # noqa: F401,E402  (tenants, users)
import app.database.models  # noqa: F401,E402  (documents)

JOB_STATUSES = ("queued", "processing", "completed", "failed", "retrying")


class IngestionJob(Base):
    __tablename__ = "ingestion_jobs"
    __table_args__ = (
        # Workers look for claimable jobs by status and time.
        Index("ix_ingestion_jobs_status_next_attempt", "status", "next_attempt_at"),
        # One job per Idempotency-Key per user: a retried upload request
        # gets the original job back instead of creating a duplicate.
        # The unique index is also what makes concurrent retries safe.
        Index(
            "uq_ingestion_jobs_idempotency_key",
            "tenant_id",
            "user_id",
            "idempotency_key",
            unique=True,
            postgresql_where=text("idempotency_key IS NOT NULL"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    tenant_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tenants.id"),
        nullable=False,
        index=True,
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id"),
        nullable=False,
    )

    # Deleting a document removes its job history with it.
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # The exact version this job indexes; two uploads of the same
    # file produce two versions and two jobs.
    document_version: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    status: Mapped[str] = mapped_column(
        String(30),
        default="queued",
        nullable=False,
        index=True,
    )

    attempts: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
    )

    # User-safe message only; full details go to the worker log.
    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    # Lease = temporary ownership while processing. worker_id names the
    # owner; the owner renews lease_expires_at (and heartbeat_at) from
    # its heartbeat. An expired lease means the owner is gone: recovery
    # requeues the job. `attempts` doubles as the fencing token: a
    # worker only acts on the job while attempts still equals the value
    # it claimed with.
    worker_id: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    heartbeat_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    # When a "retrying" job becomes claimable again.
    next_attempt_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    # Client-supplied Idempotency-Key header (opaque, validated) and a
    # SHA-256 of the request it was first used with (filename + file
    # content). Reusing a key with a different file is a conflict.
    idempotency_key: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )

    request_fingerprint: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
    )
