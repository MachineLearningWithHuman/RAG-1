"""Create a user with a given role in an EXISTING organization.

Run from the project root:
    python -m scripts.create_user
"""

import getpass

from sqlalchemy import select

from app.database.auth_models import Tenant, User
from app.database.connection import SessionLocal
from app.security.passwords import hash_password
from app.security.permissions import ROLE_PERMISSIONS


def main():

    tenant_slug = input("Organization slug: ").strip().lower()
    email = input("User email: ").strip().lower()
    role = input(f"Role {sorted(ROLE_PERMISSIONS)}: ").strip().lower()
    password = getpass.getpass("User password: ")

    if not tenant_slug or not email:
        raise ValueError("Organization slug and email are required.")

    if role not in ROLE_PERMISSIONS:
        raise ValueError(f"Role must be one of {sorted(ROLE_PERMISSIONS)}.")

    db = SessionLocal()

    try:
        tenant = db.scalar(
            select(Tenant).where(Tenant.slug == tenant_slug)
        )

        if tenant is None:
            raise ValueError(
                f"No organization with slug '{tenant_slug}'. "
                "Create it with scripts.create_admin first."
            )

        if db.scalar(select(User).where(User.email == email)):
            raise ValueError("This email is already registered.")

        user = User(
            tenant_id=tenant.id,
            email=email,
            password_hash=hash_password(password),
            role=role,
            is_active=True,
        )

        db.add(user)
        db.commit()

        print(f"User created with role '{role}'.")
        print("Tenant ID:", tenant.id)
        print("User ID:", user.id)

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


if __name__ == "__main__":
    main()
