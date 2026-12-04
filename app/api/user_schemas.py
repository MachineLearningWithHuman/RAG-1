from datetime import datetime
from typing import Literal

from pydantic import BaseModel, EmailStr, Field

# Keep in step with ROLE_PERMISSIONS in app/security/permissions.py.
Role = Literal["admin", "editor", "viewer"]


class UserCreateRequest(BaseModel):
    email: EmailStr
    # Same minimum as hash_password(); the upper bound stops
    # oversized inputs from reaching the password hasher.
    password: str = Field(min_length=12, max_length=128)
    role: Role = "viewer"


class UserUpdateRequest(BaseModel):
    role: Role | None = None
    is_active: bool | None = None


class UserResponse(BaseModel):
    id: str
    email: str
    role: str
    is_active: bool
    created_at: datetime


class UserListResponse(BaseModel):
    users: list[UserResponse]


class RoleInfo(BaseModel):
    role: str
    permissions: list[str]


class RoleListResponse(BaseModel):
    roles: list[RoleInfo]
