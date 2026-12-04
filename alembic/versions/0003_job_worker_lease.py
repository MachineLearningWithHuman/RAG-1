"""Job ownership: worker_id and heartbeat_at on ingestion_jobs.

Revision ID: 0003_job_worker_lease
Revises: 0002_ingestion_jobs
Create Date: 2026-12-05

Generated with --autogenerate (the diff contained only these two
columns). Guarded like 0002 so it is safe on a database whose tables
were created by create_all after the model change.
"""

import sqlalchemy as sa
from alembic import op

revision = "0003_job_worker_lease"
down_revision = "0002_ingestion_jobs"
branch_labels = None
depends_on = None


def _columns() -> set[str]:
    return {c["name"] for c in sa.inspect(op.get_bind()).get_columns("ingestion_jobs")}


def upgrade() -> None:
    columns = _columns()

    if "worker_id" not in columns:
        op.add_column(
            "ingestion_jobs",
            sa.Column("worker_id", sa.String(length=100), nullable=True),
        )

    if "heartbeat_at" not in columns:
        op.add_column(
            "ingestion_jobs",
            sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
        )


def downgrade() -> None:
    op.drop_column("ingestion_jobs", "heartbeat_at")
    op.drop_column("ingestion_jobs", "worker_id")
