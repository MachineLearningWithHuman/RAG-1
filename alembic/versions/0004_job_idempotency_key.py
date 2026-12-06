"""Idempotency keys on ingestion_jobs.

Revision ID: 0004_job_idempotency_key
Revises: 0003_job_worker_lease
Create Date: 2026-12-05

Adds idempotency_key and request_fingerprint, and a partial unique
index on (tenant_id, user_id, idempotency_key). Guarded like 0002/0003
so it is safe on a database already changed by create_all.
"""

import sqlalchemy as sa
from alembic import op

revision = "0004_job_idempotency_key"
down_revision = "0003_job_worker_lease"
branch_labels = None
depends_on = None

INDEX = "uq_ingestion_jobs_idempotency_key"


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    columns = {c["name"] for c in inspector.get_columns("ingestion_jobs")}
    indexes = {i["name"] for i in inspector.get_indexes("ingestion_jobs")}

    if "idempotency_key" not in columns:
        op.add_column(
            "ingestion_jobs",
            sa.Column("idempotency_key", sa.String(length=255), nullable=True),
        )

    if "request_fingerprint" not in columns:
        op.add_column(
            "ingestion_jobs",
            sa.Column("request_fingerprint", sa.String(length=64), nullable=True),
        )

    if INDEX not in indexes:
        op.create_index(
            INDEX,
            "ingestion_jobs",
            ["tenant_id", "user_id", "idempotency_key"],
            unique=True,
            postgresql_where=sa.text("idempotency_key IS NOT NULL"),
        )


def downgrade() -> None:
    op.drop_index(INDEX, table_name="ingestion_jobs")
    op.drop_column("ingestion_jobs", "request_fingerprint")
    op.drop_column("ingestion_jobs", "idempotency_key")
