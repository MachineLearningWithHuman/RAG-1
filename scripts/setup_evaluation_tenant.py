"""Create the dedicated evaluation tenant and load its synthetic corpus.

    python -m scripts.setup_evaluation_tenant [--ingest data/evaluation/corpus]
                                              [--api http://localhost:8000]

The evaluation tenant holds only synthetic documents
(data/evaluation/corpus) and one synthetic admin account; it is never a
production tenant. Credentials come from .env:

    EVALUATION_ADMIN_EMAIL=eval-admin@rag-eval.example.com
    EVALUATION_ADMIN_PASSWORD=<at least 12 characters>

Idempotent: an existing tenant or user is reused (the user must belong
to the evaluation tenant). Prints the tenant ID to put in .env as
EVALUATION_TENANT_ID.

With --ingest, every file in the folder is uploaded through the real
API (POST /ingest, as the evaluation admin), the ingestion worker code
processes the queued jobs, and each job must reach "completed".
"""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv
from sqlalchemy import select

TENANT_SLUG = "rag-eval"
TENANT_NAME = "RAG Evaluation (synthetic data)"


def ensure_tenant_and_admin(email: str, password: str) -> str:
    from app.database.auth_models import Tenant, User
    from app.database.connection import SessionLocal
    from app.security.passwords import hash_password

    db = SessionLocal()
    try:
        tenant = db.scalar(select(Tenant).where(Tenant.slug == TENANT_SLUG))
        if tenant is None:
            tenant = Tenant(name=TENANT_NAME, slug=TENANT_SLUG)
            db.add(tenant)
            db.flush()
            print("Created tenant", TENANT_SLUG)

        user = db.scalar(select(User).where(User.email == email))
        if user is None:
            db.add(User(
                tenant_id=tenant.id, email=email, password_hash=hash_password(password),
                role="admin", is_active=True,
            ))
            print("Created evaluation admin")
        elif user.tenant_id != tenant.id:
            raise SystemExit(f"{email} belongs to another tenant; choose another address.")

        db.commit()
        return str(tenant.id)
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def ingest(folder: Path, api: str, email: str, password: str) -> None:
    from app.workers.ingestion_worker import run_once

    session = requests.Session()
    login = session.post(f"{api}/auth/login", json={"email": email, "password": password}, timeout=30)
    login.raise_for_status()
    session.headers["Authorization"] = f"Bearer {login.json()['access_token']}"

    jobs = {}
    for path in sorted(folder.glob("*")):
        if not path.is_file():
            continue
        content = path.read_bytes()
        response = session.post(
            f"{api}/ingest",
            files={"file": (path.name, content, "text/plain")},
            headers={"Idempotency-Key": f"eval-{hashlib.sha256(content).hexdigest()[:32]}"},
            timeout=60,
        )
        response.raise_for_status()
        body = response.json()
        if response.status_code == 202:
            jobs[path.name] = body["job_id"]
            print(f"queued  {path.name}")
        else:
            print(f"indexed {path.name} (identical content already indexed)")

    if jobs:
        processed = run_once()
        print(f"worker processed {processed} job(s)")

    failed = []
    for name, job_id in jobs.items():
        job = session.get(f"{api}/ingestion-jobs/{job_id}", timeout=30).json()
        print(f"{job.get('status'):10} {name}")
        if job.get("status") != "completed":
            failed.append(name)
    if failed:
        raise SystemExit(f"Ingestion did not complete for: {failed}")


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ingest", type=Path, help="folder of documents to upload")
    parser.add_argument("--api", default=os.getenv("API_URL", "http://localhost:8000"))
    args = parser.parse_args()

    email = os.getenv("EVALUATION_ADMIN_EMAIL")
    password = os.getenv("EVALUATION_ADMIN_PASSWORD")
    if not email or not password or len(password) < 12:
        raise SystemExit(
            "Set EVALUATION_ADMIN_EMAIL and EVALUATION_ADMIN_PASSWORD (12+ characters) in .env."
        )

    tenant_id = ensure_tenant_and_admin(email.strip().lower(), password)
    print("EVALUATION_TENANT_ID =", tenant_id)

    configured = os.getenv("EVALUATION_TENANT_ID")
    if args.ingest:
        if configured != tenant_id:
            # Never load evaluation data into a tenant the evaluation does not read.
            sys.exit("Set EVALUATION_TENANT_ID in .env to this tenant before --ingest.")
        ingest(args.ingest, args.api.rstrip("/"), email.strip().lower(), password)


if __name__ == "__main__":
    main()
