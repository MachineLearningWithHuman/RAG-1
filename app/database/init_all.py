"""Create every table (idempotent create_all; no migrations).

    python -m app.database.init_all

Imports every model so foreign keys between them resolve, including
ingestion_jobs, which the per-area init_* scripts do not create.
Adding a column to an existing table still needs a manual ALTER TABLE.
"""

from app.database.connection import Base, engine
from app.database import (  # noqa: F401  (registers the models)
    audit_models,
    auth_models,
    evaluation_models,
    feedback_models,
    job_models,
    models,
    session_models,
    token_models,
)


def main():
    Base.metadata.create_all(bind=engine)
    print("Tables:", ", ".join(sorted(Base.metadata.tables)))


if __name__ == "__main__":
    main()
