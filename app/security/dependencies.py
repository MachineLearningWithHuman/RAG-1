
import uuid

import jwt

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy import select

from app.database.connection import SessionLocal
from app.database.auth_models import User, Tenant
from app.database.token_models import RevokedToken
from app.security.sessions import is_session_active
from app.security.jwt import decode_access_token


oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="/auth/login"
)


def ensure_token_not_revoked(db, jti: str):
    revoked = db.scalar(
        select(RevokedToken.id).where(RevokedToken.jti == jti)
    )

    if revoked:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has been revoked",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _authenticate(token: str) -> tuple[dict, dict]:
    """Validate a bearer token; return (current_user, claims).

    Decodes the JWT once, rejects revoked tokens, and confirms the
    user and tenant are still active.
    """

    credentials_error = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication token.",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        payload = decode_access_token(token)
        user_id = uuid.UUID(payload["sub"])
        tenant_id = uuid.UUID(payload["tenant_id"])
        session_id = uuid.UUID(payload["sid"])
        jti = str(payload["jti"])

    except (jwt.InvalidTokenError, ValueError, KeyError):
        raise credentials_error

    db = SessionLocal()

    try:
        # Reject logged-out tokens before doing any other work.
        ensure_token_not_revoked(db, jti)

        # The session this access token belongs to must still be
        # active (not logged out, logged-out-everywhere, or revoked
        # after refresh-token reuse).
        if not is_session_active(db, session_id, user_id):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Session has been revoked",
                headers={"WWW-Authenticate": "Bearer"},
            )

        user = db.scalar(
            select(User).where(
                User.id == user_id,
                User.tenant_id == tenant_id,
                User.is_active.is_(True),
            )
        )

        if user is None:
            raise credentials_error

        tenant = db.scalar(
            select(Tenant).where(
                Tenant.id == user.tenant_id,
                Tenant.is_active.is_(True),
            )
        )

        if tenant is None:
            raise credentials_error

        # Return a detached snapshot with only the attributes
        # needed by downstream authorization.
        current_user = {
            "id": str(user.id),
            "email": user.email,
            "tenant_id": str(user.tenant_id),
            "role": user.role,
        }

        return current_user, payload

    finally:
        db.close()


def get_current_user(
    token: str = Depends(oauth2_scheme),
):
    current_user, _ = _authenticate(token)
    return current_user


def get_current_user_with_claims(
    token: str = Depends(oauth2_scheme),
) -> tuple[dict, dict]:
    """Like get_current_user, but also returns the decoded JWT
    claims (jti, exp, ...) so logout needn't decode it again."""
    return _authenticate(token)
