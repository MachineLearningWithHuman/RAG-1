import uuid

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select

from app.database.audit_models import AuditEvent
from app.database.connection import get_db
from app.security.permissions import require_admin

router = APIRouter(prefix="/audit", tags=["Audit"])


@router.get("/events")
def list_audit_events(
    limit: int = Query(default=50, ge=1, le=200),
    event_type: str | None = Query(default=None, max_length=64),
    outcome: str | None = Query(default=None, max_length=16),
    current_user=Depends(require_admin),
    db=Depends(get_db),
):
    """Newest audit events for the administrator's own tenant only."""

    statement = select(AuditEvent).where(
        # Tenant isolation: never return other tenants' events.
        AuditEvent.tenant_id == uuid.UUID(current_user["tenant_id"])
    )

    if event_type:
        statement = statement.where(AuditEvent.event_type == event_type)

    if outcome:
        statement = statement.where(AuditEvent.outcome == outcome)

    events = db.scalars(
        statement.order_by(AuditEvent.created_at.desc()).limit(limit)
    ).all()

    return [
        {
            "event_type": event.event_type,
            "outcome": event.outcome,
            "user_id": str(event.user_id) if event.user_id else None,
            "resource_type": event.resource_type,
            "resource_id": event.resource_id,
            "ip_address": event.ip_address,
            "details": event.details,
            "created_at": event.created_at.isoformat(),
        }
        for event in events
    ]
