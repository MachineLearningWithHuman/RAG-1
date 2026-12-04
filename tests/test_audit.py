import app.security.audit as audit
from app.security.audit import _sanitize, record_audit_event


def test_sanitize_drops_sensitive_keys():
    details = {
        "reason": "bad_password",
        "password": "hunter2",
        "access_token": "eyJ...",
        "refresh_token": "abc",
        "Authorization": "Bearer x",
        "api_key": "sk-123",
        "question": "what is our revenue?",
        "prompt": "system prompt",
        "file_content": "raw document bytes",
    }

    assert _sanitize(details) == {"reason": "bad_password"}


def test_sanitize_keeps_safe_metadata():
    details = {
        "filename": "report.pdf",
        "size_bytes": 1024,
        "query_length_chars": 42,
        "top_k": 3,
    }

    assert _sanitize(details) == details


def test_sanitize_handles_none():
    assert _sanitize(None) == {}


class _FailingSession:
    def add(self, _):
        raise RuntimeError("database unavailable")

    def commit(self):
        pass

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True


def test_audit_write_failure_never_raises(monkeypatch):
    session = _FailingSession()
    monkeypatch.setattr(audit, "SessionLocal", lambda: session)

    # Must not raise: auditing never breaks the audited request.
    record_audit_event(event_type="auth.login", outcome="success")

    assert session.rolled_back
    assert session.closed
