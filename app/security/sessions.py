"""Refresh-token sessions: creation, rotation, reuse detection, revocation.

Rules
-----
* Raw refresh tokens are never stored or logged; only SHA-256 hashes.
* Rotation (lookup -> revoke old -> insert new) runs in one transaction
  with SELECT ... FOR UPDATE on the presented row, so two concurrent
  refreshes of the same token cannot both succeed.
* Presenting a token that was already rotated is treated as reuse
  (theft or replay): the whole session family is revoked and the user
  must log in again.
"""

import logging
import os
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.database.auth_models import Tenant, User
from app.database.session_models import UserSession
from app.security.refresh_tokens import (
    generate_refresh_token,
    hash_refresh_token,
)

logger = logging.getLogger("rag.auth")

REFRESH_TOKEN_EXPIRE_DAYS = int(
    os.getenv("REFRESH_TOKEN_EXPIRE_DAYS", "7")
)


class RefreshTokenError(Exception):
    """Refresh failed; the client must log in again.

    reason is an internal code for auditing (never shown to the
    client): unknown, revoked, reuse_detected, expired, inactive.
    user_id is set when the token matched a known session.
    """

    def __init__(self, reason: str, user_id=None):
        super().__init__(reason)
        self.reason = reason
        self.user_id = user_id


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _new_row(
    user_id: uuid.UUID,
    family_id: uuid.UUID,
    generation: int,
    family_created_at: datetime,
    user_agent: str | None,
    ip_address: str | None,
) -> tuple[str, UserSession]:
    raw_token = generate_refresh_token()
    now = _now()

    row = UserSession(
        id=uuid.uuid4(),
        user_id=user_id,
        family_id=family_id,
        generation=generation,
        refresh_token_hash=hash_refresh_token(raw_token),
        created_at=now,
        family_created_at=family_created_at,
        expires_at=now + timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS),
        user_agent=(user_agent or "")[:512] or None,
        ip_address=(ip_address or "")[:64] or None,
    )

    return raw_token, row


def create_session(
    db: Session,
    user: User,
    user_agent: str | None = None,
    ip_address: str | None = None,
) -> tuple[str, UserSession]:
    """Start a new session family at login. Caller commits."""

    raw_token, row = _new_row(
        user_id=user.id,
        family_id=uuid.uuid4(),
        generation=1,
        family_created_at=_now(),
        user_agent=user_agent,
        ip_address=ip_address,
    )

    db.add(row)
    return raw_token, row


def revoke_family(db: Session, family_id, reason: str) -> int:
    """Revoke every still-active token in a family. Caller commits."""

    result = db.execute(
        update(UserSession)
        .where(
            UserSession.family_id == uuid.UUID(str(family_id)),
            UserSession.revoked_at.is_(None),
        )
        .values(revoked_at=_now(), revoked_reason=reason)
    )
    return result.rowcount


def revoke_all_user_sessions(db: Session, user_id, reason: str) -> int:
    """Revoke every active session of a user. Caller commits.

    Call this when a user is disabled or changes their password.
    """

    result = db.execute(
        update(UserSession)
        .where(
            UserSession.user_id == uuid.UUID(str(user_id)),
            UserSession.revoked_at.is_(None),
        )
        .values(revoked_at=_now(), revoked_reason=reason)
    )
    return result.rowcount


def is_session_active(db: Session, family_id, user_id) -> bool:
    """True if the family still has an unrevoked, unexpired token.

    Used when validating access tokens, so revoking a session also
    invalidates access tokens issued under it.
    """

    return db.scalar(
        select(UserSession.id)
        .where(
            UserSession.family_id == uuid.UUID(str(family_id)),
            UserSession.user_id == uuid.UUID(str(user_id)),
            UserSession.revoked_at.is_(None),
            UserSession.expires_at > _now(),
        )
        .limit(1)
    ) is not None


def rotate_refresh_token(
    db: Session,
    raw_token: str,
    user_agent: str | None = None,
    ip_address: str | None = None,
) -> tuple[User, str, UserSession]:
    """Exchange a refresh token for a new one (single transaction).

    Returns (user, new_raw_refresh_token, new_row). Commits on
    success. On any failure, commits whatever revocation the failure
    requires and raises RefreshTokenError.
    """

    token_hash = hash_refresh_token(raw_token)

    # Lock the presented row. A concurrent refresh of the same token
    # waits here, then sees it already rotated (-> reuse detection).
    row = db.scalar(
        select(UserSession)
        .where(UserSession.refresh_token_hash == token_hash)
        .with_for_update()
    )

    if row is None:
        db.rollback()
        raise RefreshTokenError("unknown")

    user_id = row.user_id

    if row.revoked_at is not None:
        if row.revoked_reason == "rotated":
            # An old generation was replayed: assume theft and kill
            # the whole family, including the current valid token.
            revoked = revoke_family(db, row.family_id, "reuse_detected")
            db.commit()
            logger.warning(
                "refresh_token_reuse_detected",
                extra={
                    "operation": "auth_refresh",
                    "status": "reuse_detected",
                },
            )
            logger.info(
                "session family %s revoked after reuse "
                "(user %s, generation %s, %s token(s) revoked)",
                row.family_id, row.user_id, row.generation, revoked,
            )
            raise RefreshTokenError("reuse_detected", user_id)

        db.rollback()
        raise RefreshTokenError("revoked", user_id)

    if row.expires_at <= _now():
        row.revoked_at = _now()
        row.revoked_reason = "expired"
        db.commit()
        raise RefreshTokenError("expired", user_id)

    user = db.get(User, row.user_id)
    tenant = db.get(Tenant, user.tenant_id) if user else None

    if (
        user is None
        or not user.is_active
        or tenant is None
        or not tenant.is_active
    ):
        revoke_family(db, row.family_id, "user_inactive")
        db.commit()
        raise RefreshTokenError("inactive", user_id)

    new_raw_token, new_row = _new_row(
        user_id=row.user_id,
        family_id=row.family_id,
        generation=row.generation + 1,
        family_created_at=row.family_created_at,
        user_agent=user_agent,
        ip_address=ip_address,
    )

    db.add(new_row)
    db.flush()

    row.revoked_at = _now()
    row.revoked_reason = "rotated"
    row.replaced_by_id = new_row.id

    db.commit()

    return user, new_raw_token, new_row
