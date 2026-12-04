
import getpass

from sqlalchemy import select

from app.database.connection import SessionLocal
from app.database.auth_models import Tenant, User
from app.security.passwords import hash_password


def main():

    tenant_name = input("Organization name: ").strip()
    tenant_slug = input("Organization slug: ").strip().lower()
    email = input("Admin email: ").strip().lower()
    password = getpass.getpass("Admin password: ")

    if not tenant_name or not tenant_slug or not email:
        raise ValueError("All fields are required.")

    if len(password) < 12:
        raise ValueError("Password must contain at least 12 characters.")

    db = SessionLocal()

    try:
        existing = db.scalar(
            select(User).where(User.email == email)
        )

        if existing:
            raise ValueError("This email is already registered.")

        tenant = db.scalar(
            select(Tenant).where(Tenant.slug == tenant_slug)
        )

        if tenant is None:
            tenant = Tenant(
                name=tenant_name,
                slug=tenant_slug,
            )
            db.add(tenant)
            db.flush()

        user = User(
            tenant_id=tenant.id,
            email=email,
            password_hash=hash_password(password),
            role="admin",
            is_active=True,
        )

        db.add(user)
        db.commit()

        print("Administrator created successfully.")
        print("Tenant ID:", tenant.id)
        print("User ID:", user.id)

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()


if __name__ == "__main__":
    main()
