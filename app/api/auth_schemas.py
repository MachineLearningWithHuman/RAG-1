
from datetime import datetime

from pydantic import BaseModel, EmailStr, Field


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    refresh_token: str
    refresh_expires_in: int


class RefreshRequest(BaseModel):
    # Sent in the JSON body, never in the URL, so it stays out of
    # access logs and browser history.
    refresh_token: str = Field(min_length=32, max_length=256)


class SessionInfo(BaseModel):
    session_id: str
    started_at: datetime
    last_refreshed_at: datetime
    expires_at: datetime
    user_agent: str | None = None
    ip_address: str | None = None
    current: bool


class SessionListResponse(BaseModel):
    sessions: list[SessionInfo]


class CurrentUserResponse(BaseModel):
    id: str
    email: str
    tenant_id: str
    role: str
