"""Audit-logging smoke test against a RUNNING API.

Runs the 7 checks:
  1. admin login succeeds
  2. wrong-password login is rejected
  3. document upload succeeds
  4. RAG query succeeds
  5. /audit/events works with an admin token
  6. the matching audit events are present (and contain no password)
  7. /audit/events with a viewer token returns 403

Prerequisites: uvicorn running, plus an admin and a viewer user in the
same organization (scripts.create_admin / scripts.create_user).

Run from the project root:
    python -m scripts.audit_smoke_test --admin-email A --viewer-email V

Passwords are prompted for (not echoed). For non-interactive runs set
AUDIT_TEST_ADMIN_PASSWORD and AUDIT_TEST_VIEWER_PASSWORD instead.
"""

import argparse
import getpass
import os
import sys
from datetime import datetime, timedelta, timezone

import httpx

failures = 0


def check(name: str, ok: bool, info: str = "") -> None:
    global failures
    print(f"{'PASS' if ok else 'FAIL'}  {name} {info}".rstrip())
    if not ok:
        failures += 1


def password_for(env_var: str, email: str) -> str:
    return os.getenv(env_var) or getpass.getpass(f"Password for {email}: ")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--admin-email", required=True)
    parser.add_argument("--viewer-email", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    admin_password = password_for("AUDIT_TEST_ADMIN_PASSWORD", args.admin_email)
    viewer_password = password_for("AUDIT_TEST_VIEWER_PASSWORD", args.viewer_email)

    started = datetime.now(timezone.utc) - timedelta(seconds=5)
    api = httpx.Client(base_url=args.base_url, timeout=300)

    # 1. Successful login
    r = api.post("/auth/login", json={"email": args.admin_email, "password": admin_password})
    check("1. admin login", r.status_code == 200, f"(HTTP {r.status_code})")
    if r.status_code != 200:
        print("Cannot continue without an admin token.")
        return 1
    admin = {"Authorization": f"Bearer {r.json()['access_token']}"}

    # 2. Wrong password
    r = api.post("/auth/login", json={"email": args.admin_email, "password": "definitely-wrong-password"})
    check("2. wrong-password login rejected", r.status_code == 401, f"(HTTP {r.status_code})")

    # 3. Upload
    content = b"Audit smoke test document.\nThe forecasting platform uses LightGBM.\n"
    r = api.post("/ingest", headers=admin, files={"file": ("audit_smoke_test.txt", content, "text/plain")})
    document_id = r.json().get("document_id") if r.status_code == 200 else None
    check("3. upload document", r.status_code == 200, f"(HTTP {r.status_code})")

    # 4. RAG query
    r = api.post("/query", headers=admin, json={"question": "Which algorithm does the forecasting platform use?", "top_k": 3})
    check("4. RAG query", r.status_code == 200, f"(HTTP {r.status_code})")

    # 5. Audit events as admin
    r = api.get("/audit/events", headers=admin, params={"limit": 200})
    check("5. /audit/events as admin", r.status_code == 200, f"(HTTP {r.status_code}, {len(r.json()) if r.status_code == 200 else 0} events)")
    events = r.json() if r.status_code == 200 else []

    # 6. Events from this run are present
    recent = [e for e in events if datetime.fromisoformat(e["created_at"]) >= started]
    for event_type, outcome in [
        ("auth.login", "success"),
        ("auth.login_failed", "failure"),
        ("document.upload", "success"),
        ("rag.query", "success"),
    ]:
        found = any(e["event_type"] == event_type and e["outcome"] == outcome for e in recent)
        check(f"6. event {event_type} / {outcome}", found)
    check("6. no password or token in audit output", admin_password not in r.text and "Bearer" not in r.text)

    # 7. Viewer is denied
    r = api.post("/auth/login", json={"email": args.viewer_email, "password": viewer_password})
    if r.status_code != 200:
        check("7. viewer login", False, f"(HTTP {r.status_code})")
    else:
        viewer = {"Authorization": f"Bearer {r.json()['access_token']}"}
        r = api.get("/audit/events", headers=viewer)
        check("7. /audit/events as viewer -> 403", r.status_code == 403, f"(HTTP {r.status_code})")

    # Clean up the test document
    if document_id:
        api.delete(f"/documents/{document_id}", headers=admin)

    print()
    print("All checks passed." if failures == 0 else f"{failures} check(s) failed.")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
