"""User management for tenant administrators.

Every route requires the user:manage permission (admin role) and is
scoped to the administrator's own tenant: the tenant always comes
from the access token, never from the request.
"""

import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.api.user_schemas import (
    RoleInfo,
    RoleListResponse,
    UserCreateRequest,
    UserListResponse,
    UserResponse,
    UserUpdateRequest,
)
from app.database.auth_models import User
from app.database.connection import get_db
from app.security.audit import client_ip, record_audit_event
from app.security.passwords import hash_password
from app.security.permissions import ROLE_PERMISSIONS, require_admin
from app.security.sessions import revoke_all_user_sessions

router = APIRouter(prefix="/users", tags=["User management"])


def _to_response(user: User) -> UserResponse:
    return UserResponse(
        id=str(user.id),
        email=user.email,
        role=user.role,
        is_active=user.is_active,
        created_at=user.created_at,
    )


def _get_tenant_user(db, user_id: str, tenant_id: str) -> User:
    """404 for malformed, unknown and other-tenant IDs alike."""

    try:
        parsed_id = uuid.UUID(user_id)
    except ValueError:
        parsed_id = None

    user = None
    if parsed_id is not None:
        user = db.scalar(
            select(User).where(
                User.id == parsed_id,
                User.tenant_id == uuid.UUID(tenant_id),
            )
        )

    if user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )

    return user


@router.get("/roles", response_model=RoleListResponse)
def list_roles(current_user=Depends(require_admin)):
    return RoleListResponse(
        roles=[
            RoleInfo(role=role, permissions=sorted(permissions))
            for role, permissions in ROLE_PERMISSIONS.items()
        ]
    )


@router.get("", response_model=UserListResponse)
def list_users(
    current_user=Depends(require_admin),
    db=Depends(get_db),
):
    users = db.scalars(
        select(User)
        .where(User.tenant_id == uuid.UUID(current_user["tenant_id"]))
        .order_by(User.created_at)
    ).all()

    return UserListResponse(users=[_to_response(user) for user in users])


@router.post(
    "",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_user(
    payload: UserCreateRequest,
    request: Request,
    current_user=Depends(require_admin),
    db=Depends(get_db),
):
    email = payload.email.lower()

    def audit(outcome, resource_id=None, reason=None):
        details = {"role": payload.role}
        if reason:
            details["reason"] = reason
        # Never the password; the email is not recorded either.
        record_audit_event(
            event_type="user.create",
            outcome=outcome,
            tenant_id=current_user["tenant_id"],
            user_id=current_user["id"],
            resource_type="user",
            resource_id=resource_id,
            ip_address=client_ip(request),
            details=details,
        )

    if db.scalar(select(User.id).where(User.email == email)):
        audit("failure", reason="email_exists")
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This email is already registered.",
        )

    user = User(
        tenant_id=uuid.UUID(current_user["tenant_id"]),
        email=email,
        password_hash=hash_password(payload.password),
        role=payload.role,
        is_active=True,
    )
    db.add(user)

    try:
        db.commit()
    except IntegrityError:
        # Lost a race with a concurrent request for the same email.
        db.rollback()
        audit("failure", reason="email_exists")
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This email is already registered.",
        )

    db.refresh(user)
    audit("success", resource_id=str(user.id))

    return _to_response(user)


@router.patch("/{user_id}", response_model=UserResponse)
def update_user(
    user_id: str,
    payload: UserUpdateRequest,
    request: Request,
    current_user=Depends(require_admin),
    db=Depends(get_db),
):
    if payload.role is None and payload.is_active is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Nothing to update.",
        )

    user = _get_tenant_user(db, user_id, current_user["tenant_id"])

    # An administrator cannot lock themselves out (and, with a single
    # admin, leave the tenant with nobody who can manage users).
    if str(user.id) == current_user["id"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="You cannot change your own role or status.",
        )

    changes = {}

    if payload.role is not None and payload.role != user.role:
        changes["role"] = {"from": user.role, "to": payload.role}
        user.role = payload.role

    if payload.is_active is not None and payload.is_active != user.is_active:
        changes["is_active"] = {"from": user.is_active, "to": payload.is_active}
        user.is_active = payload.is_active

    revoked_sessions = 0
    if changes.get("is_active", {}).get("to") is False:
        # Disabled users are already refused on every request; this
        # also kills their refresh tokens.
        revoked_sessions = revoke_all_user_sessions(db, user.id, "user_disabled")

    db.commit()
    db.refresh(user)

    if changes:
        record_audit_event(
            event_type="user.update",
            outcome="success",
            tenant_id=current_user["tenant_id"],
            user_id=current_user["id"],
            resource_type="user",
            resource_id=str(user.id),
            ip_address=client_ip(request),
            details={"changes": changes, "revoked_sessions": revoked_sessions},
        )

    return _to_response(user)
