
from app.database.connection import Base, engine
from app.database.auth_models import Tenant, User
from app.database.token_models import RevokedToken
from app.database.session_models import UserSession
from app.database.audit_models import AuditEvent


def initialize():
    Base.metadata.create_all(
        bind=engine,
        tables=[
            Tenant.__table__,
            User.__table__,
            RevokedToken.__table__,
            UserSession.__table__,
            AuditEvent.__table__,
        ],
    )

    print("Authentication tables initialized.")


if __name__ == "__main__":
    initialize()
