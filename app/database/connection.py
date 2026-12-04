from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, DeclarativeBase

from app.core.config import settings

if not settings.DATABASE_URL:
    raise RuntimeError(
        "DATABASE_URL is missing from your .env file."
    )


class Base(DeclarativeBase):
    pass


# Pool sizes are starting values: tune them against PostgreSQL's
# max_connections and the expected number of concurrent requests.
engine = create_engine(
    settings.DATABASE_URL,
    pool_pre_ping=True,
    pool_size=10,
    max_overflow=20,
    connect_args={
        # Fail fast instead of hanging when PostgreSQL is unreachable.
        "connect_timeout": settings.POSTGRES_CONNECT_TIMEOUT_SECONDS,
    },
    echo=False,
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False,
)


def get_db():
    """FastAPI-compatible database session dependency."""

    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()
