
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from app.security.rate_limit import limiter
from app.api.auth_schemas import (
    CurrentUserResponse,
    LoginRequest,
    RefreshRequest,
    SessionInfo,
    SessionListResponse,
    TokenResponse,
)
from app.database.auth_models import Tenant, User
from app.database.connection import SessionLocal, get_db
from app.database.session_models import UserSession
from app.database.token_models import RevokedToken
from app.security.dependencies import (
    get_current_user,
    get_current_user_with_claims,
)
from app.security.jwt import (
    ACCESS_TOKEN_EXPIRE_MINUTES,
    create_access_token,
)
from app.security.audit import client_ip, record_audit_event
from app.security.passwords import verify_password
from app.security.sessions import (
    REFRESH_TOKEN_EXPIRE_DAYS,
    RefreshTokenError,
    create_session,
    revoke_all_user_sessions,
    revoke_family,
    rotate_refresh_token,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _client_info(request: Request) -> tuple[str | None, str | None]:
    user_agent = request.headers.get("user-agent")
    ip_address = request.client.host if request.client else None
    return user_agent, ip_address


def _token_response(user, session_id, refresh_token: str) -> TokenResponse:
    return TokenResponse(
        access_token=create_access_token(user, session_id),
        expires_in=ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        refresh_token=refresh_token,
        refresh_expires_in=REFRESH_TOKEN_EXPIRE_DAYS * 24 * 60 * 60,
    )


def _revoke_access_token(db, current_user: dict, payload: dict) -> None:
    """Deny-list the presented access token's jti. Caller commits."""
    db.add(
        RevokedToken(
            jti=str(payload["jti"]),
            user_id=uuid.UUID(current_user["id"]),
            expires_at=datetime.fromtimestamp(
                payload["exp"],
                tz=timezone.utc,
            ),
        )
    )


def _commit_ignoring_duplicate_revocation(db) -> None:
    try:
        db.commit()
    except IntegrityError:
        # Concurrent logout with the same access token: its jti is
        # already revoked, which is the outcome we want.
        db.rollback()

@router.post("/login", response_model=TokenResponse)
@limiter.limit("5/minute")
def login(payload: LoginRequest, request: Request):

    db = SessionLocal()
    ip_address = client_ip(request)

    def login_failed(reason: str, user=None) -> None:
        # Never record the password; the email is also omitted.
        # user/tenant are None when the email is unknown.
        record_audit_event(
            event_type="auth.login_failed",
            outcome="failure",
            tenant_id=user.tenant_id if user else None,
            user_id=user.id if user else None,
            ip_address=ip_address,
            details={"reason": reason},
        )

    try:
        user = db.scalar(
            select(User).where(
                User.email == payload.email.lower()
            )
        )

        if user is None or not verify_password(
            payload.password,
            user.password_hash,
        ):
            login_failed(
                "unknown_user" if user is None else "bad_password",
                user,
            )
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email or password.",
            )

        if not user.is_active:
            login_failed("user_disabled", user)
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="User account is disabled.",
            )

        tenant = db.scalar(
            select(Tenant).where(
                Tenant.id == user.tenant_id,
                Tenant.is_active.is_(True),
            )
        )

        if tenant is None:
            login_failed("tenant_disabled", user)
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Tenant account is disabled.",
            )

        # Each login starts a new session family.
        user_agent, ip_address = _client_info(request)
        refresh_token, session = create_session(
            db, user, user_agent, ip_address
        )
        db.commit()

        record_audit_event(
            event_type="auth.login",
            outcome="success",
            tenant_id=user.tenant_id,
            user_id=user.id,
            resource_type="session",
            resource_id=str(session.family_id),
            ip_address=ip_address,
        )

        return _token_response(user, session.family_id, refresh_token)

    finally:
        db.close()


@router.post("/refresh", response_model=TokenResponse)
def refresh(payload: RefreshRequest, request: Request):
    """Rotate the refresh token and issue a new access token.

    A refresh token can be used exactly once. Replaying an already
    rotated token revokes the whole session (reuse detection).
    """

    db = SessionLocal()

    try:
        user_agent, ip_address = _client_info(request)

        try:
            user, new_refresh_token, session = rotate_refresh_token(
                db,
                payload.refresh_token,
                user_agent,
                ip_address,
            )
        except RefreshTokenError as exc:
            # The token is never logged; only the reason and, when
            # known, the session's owner.
            owner = db.get(User, exc.user_id) if exc.user_id else None

            record_audit_event(
                event_type=(
                    "auth.token_reuse_detected"
                    if exc.reason == "reuse_detected"
                    else "auth.token_refresh"
                ),
                outcome="failure",
                tenant_id=owner.tenant_id if owner else None,
                user_id=exc.user_id,
                ip_address=ip_address,
                details={"reason": exc.reason},
            )

            # Same response for every failure (unknown, expired,
            # revoked, reused) so callers learn nothing extra.
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired refresh token. Please log in again.",
            )

        record_audit_event(
            event_type="auth.token_refresh",
            outcome="success",
            tenant_id=user.tenant_id,
            user_id=user.id,
            resource_type="session",
            resource_id=str(session.family_id),
            ip_address=ip_address,
            details={"generation": session.generation},
        )

        return _token_response(user, session.family_id, new_refresh_token)

    finally:
        db.close()


@router.get("/me", response_model=CurrentUserResponse)
def get_me(current_user=Depends(get_current_user)):
    return current_user


@router.post("/logout")
def logout(
    request: Request,
    auth=Depends(get_current_user_with_claims),
    db=Depends(get_db),
):
    """Revoke the current session (its refresh token and every access
    token issued under it)."""

    # Claims come from the dependency that already validated the
    # token, so the JWT is decoded only once per request.
    current_user, payload = auth

    revoke_family(db, payload["sid"], "logout")
    _revoke_access_token(db, current_user, payload)
    _commit_ignoring_duplicate_revocation(db)

    record_audit_event(
        event_type="auth.logout",
        outcome="success",
        tenant_id=current_user["tenant_id"],
        user_id=current_user["id"],
        resource_type="session",
        resource_id=payload["sid"],
        ip_address=client_ip(request),
        details={"scope": "current_session"},
    )

    return {"status": "logged_out"}


@router.post("/logout-all")
def logout_all(
    request: Request,
    auth=Depends(get_current_user_with_claims),
    db=Depends(get_db),
):
    """Revoke every session belonging to the current user."""

    current_user, payload = auth

    revoked = revoke_all_user_sessions(
        db, current_user["id"], "logout_all"
    )
    _revoke_access_token(db, current_user, payload)
    _commit_ignoring_duplicate_revocation(db)

    record_audit_event(
        event_type="auth.logout",
        outcome="success",
        tenant_id=current_user["tenant_id"],
        user_id=current_user["id"],
        ip_address=client_ip(request),
        details={"scope": "all_sessions", "sessions_revoked": revoked},
    )

    return {"status": "logged_out_all", "sessions_revoked": revoked}


@router.get("/sessions", response_model=SessionListResponse)
def list_sessions(
    auth=Depends(get_current_user_with_claims),
    db=Depends(get_db),
):
    """List the current user's active sessions (one per login)."""

    current_user, payload = auth

    # Each active family has exactly one unrevoked token: its
    # latest generation.
    rows = db.scalars(
        select(UserSession)
        .where(
            UserSession.user_id == uuid.UUID(current_user["id"]),
            UserSession.revoked_at.is_(None),
            UserSession.expires_at > datetime.now(timezone.utc),
        )
        .order_by(UserSession.created_at.desc())
    ).all()

    return SessionListResponse(
        sessions=[
            SessionInfo(
                session_id=str(row.family_id),
                started_at=row.family_created_at,
                last_refreshed_at=row.created_at,
                expires_at=row.expires_at,
                user_agent=row.user_agent,
                ip_address=row.ip_address,
                current=str(row.family_id) == payload["sid"],
            )
            for row in rows
        ]
    )
