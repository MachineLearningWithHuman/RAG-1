
from fastapi import Depends, HTTPException, Request, status

from app.security.audit import client_ip, record_audit_event
from app.security.dependencies import get_current_user


ROLE_PERMISSIONS = {
    "admin": {
        "rag:query",
        "document:read",
        "document:upload",
        "document:delete",
        "user:manage",
        "tenant:manage",
    },
    "editor": {
        "rag:query",
        "document:read",
        "document:upload",
        "document:delete",
    },
    "viewer": {
        "rag:query",
        "document:read",
    },
}


def require_permission(permission: str):

    def permission_dependency(
        request: Request,
        current_user=Depends(get_current_user),
    ):
        role = current_user["role"]

        permissions = ROLE_PERMISSIONS.get(role, set())

        if permission not in permissions:
            record_audit_event(
                event_type="security.permission_denied",
                outcome="denied",
                tenant_id=current_user["tenant_id"],
                user_id=current_user["id"],
                ip_address=client_ip(request),
                details={
                    "required_permission": permission,
                    "role": role,
                    "method": request.method,
                    "path": request.url.path,
                },
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to perform this operation.",
            )

        return current_user

    return permission_dependency


require_admin = require_permission("user:manage")
require_editor = require_permission("document:upload")
require_viewer = require_permission("document:read")
require_rag_access = require_permission("rag:query")
