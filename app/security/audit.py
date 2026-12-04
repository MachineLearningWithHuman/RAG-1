"""Security audit events.

record_audit_event() writes in its OWN short-lived session, so it
never commits or rolls back the caller's transaction (committing a
shared session mid-operation could persist half-finished work), and
it never raises: an audit-write failure is logged but does not break
the request being audited.
"""

import logging
import uuid

from fastapi import Request

from app.database.audit_models import AuditEvent
from app.database.connection import SessionLocal

logger = logging.getLogger("rag.audit")

# Keys that must never be stored in audit details, whatever the
# caller passes. Matched case-insensitively as substrings.
_SENSITIVE_KEY_PARTS = (
    "password",
    "token",
    "secret",
    "authorization",
    "api_key",
    "apikey",
    "cookie",
    "question",
    "prompt",
    "content",
)


def _sanitize(details: dict | None) -> dict:
    if not details:
        return {}

    return {
        key: value
        for key, value in details.items()
        if not any(part in key.lower() for part in _SENSITIVE_KEY_PARTS)
    }


def _as_uuid(value):
    if value is None:
        return None
    try:
        return uuid.UUID(str(value))
    except ValueError:
        return None


def client_ip(request: Request | None) -> str | None:
    if request is None or request.client is None:
        return None
    return request.client.host


def record_audit_event(
    event_type: str,
    outcome: str,
    tenant_id=None,
    user_id=None,
    resource_type=None,
    resource_id=None,
    ip_address=None,
    details=None,
) -> None:
    db = SessionLocal()

    try:
        db.add(
            AuditEvent(
                event_type=event_type,
                outcome=outcome,
                tenant_id=_as_uuid(tenant_id),
                user_id=_as_uuid(user_id),
                resource_type=resource_type,
                resource_id=(
                    str(resource_id)[:255] if resource_id else None
                ),
                ip_address=(ip_address or None) and ip_address[:64],
                details=_sanitize(details),
            )
        )
        db.commit()

    except Exception:
        db.rollback()
        logger.exception(
            "audit_write_failed",
            extra={"operation": event_type, "status": outcome},
        )

    finally:
        db.close()
