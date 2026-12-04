import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, ForeignKey, Index, JSON, String
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.database.connection import Base


class AuditEvent(Base):
    """Who did what to which resource, from where, and the outcome.

    Never store passwords, JWTs, refresh tokens, API keys, document
    contents or raw query text here.
    """

    __tablename__ = "audit_events"

    __table_args__ = (
        # The admin API lists a tenant's newest events first.
        Index(
            "ix_audit_events_tenant_created",
            "tenant_id",
            "created_at",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    # Null when unknown, e.g. a failed login for an unknown email.
    tenant_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tenants.id"),
        nullable=True,
        index=True,
    )

    user_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id"),
        nullable=True,
        index=True,
    )

    # e.g. auth.login, document.delete, security.permission_denied
    event_type: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
    )

    # success | failure | denied
    outcome: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
    )

    resource_type: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
    )

    resource_id: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )

    ip_address: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
    )

    # Small, non-sensitive context (reason codes, counts, paths).
    details: Mapped[dict] = mapped_column(
        JSON,
        nullable=False,
        default=dict,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
