"""Create the synthetic load-test tenant, account and knowledge document.

    $env:LOADTEST_PASSWORD = "<a strong password, 12+ characters>"
    python -m load_tests.setup_load_tenant

Creates (idempotently):
- tenant  slug "loadtest" (synthetic; never a real customer tenant)
- user    LOADTEST_EMAIL (default loadtest@example.com), role viewer:
          it can query, nothing else
- the document load_tests/data/synthetic_supply_chain.txt, indexed
  synchronously (needs Ollama and Qdrant), so /query exercises the
  full retrieval, reranking and generation path.

The password is read from LOADTEST_PASSWORD (or prompted); it is never
printed or stored anywhere except as a hash.
"""

import argparse
import getpass
import os
from pathlib import Path

from sqlalchemy import select

from app.database.auth_models import Tenant, User
from app.database.connection import SessionLocal
from app.database.ingestion_service import DocumentIngestionService
from app.security.passwords import hash_password

TENANT_SLUG = "loadtest"
SEED_FILE = Path(__file__).parent / "data" / "synthetic_supply_chain.txt"


def _password() -> str:
    password = os.getenv("LOADTEST_PASSWORD") or getpass.getpass("Load-test password: ")
    if len(password) < 12:
        raise SystemExit("LOADTEST_PASSWORD must be at least 12 characters.")
    return password


def ensure_account(email: str) -> tuple:
    with SessionLocal() as db:
        tenant = db.scalar(select(Tenant).where(Tenant.slug == TENANT_SLUG))
        if tenant is None:
            tenant = Tenant(name="Load test (synthetic)", slug=TENANT_SLUG, is_active=True)
            db.add(tenant)
            db.flush()
            print(f"Created tenant '{TENANT_SLUG}'.")

        user = db.scalar(select(User).where(User.email == email))
        if user is not None and user.tenant_id != tenant.id:
            # Never turn a real account into a load-test account.
            raise SystemExit(f"{email} belongs to another tenant; choose another LOADTEST_EMAIL.")

        if user is None:
            user = User(
                tenant_id=tenant.id,
                email=email,
                password_hash=hash_password(_password()),
                role="viewer",
                is_active=True,
            )
            db.add(user)
            print(f"Created load-test user {email} (viewer).")
        else:
            print(f"Load-test user {email} already exists.")

        db.commit()
        return tenant.id, user.id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-seed", action="store_true", help="do not index the sample document")
    args = parser.parse_args()

    email = os.getenv("LOADTEST_EMAIL", "loadtest@example.com").strip().lower()
    tenant_id, user_id = ensure_account(email)

    if not args.skip_seed:
        print("Indexing the synthetic document (Ollama + Qdrant)...")
        result = DocumentIngestionService().ingest(SEED_FILE, tenant_id, user_id)
        print(f"Seed document: {result.get('status')} (version {result.get('version')}).")


if __name__ == "__main__":
    main()
