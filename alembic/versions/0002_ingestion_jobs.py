"""Background ingestion: ingestion_jobs table, stored upload path.

Revision ID: 0002_ingestion_jobs
Revises: 0001_baseline
Create Date: 2026-12-04

Generated with --autogenerate (the diff contained only these objects),
then made safe to run on a database whose tables were created by the
init_* scripts after this model change (create_all already added the
column there).
"""

import sqlalchemy as sa
from alembic import op

revision = "0002_ingestion_jobs"
down_revision = "0001_baseline"
branch_labels = None
depends_on = None


def _inspector():
    return sa.inspect(op.get_bind())


def upgrade() -> None:
    inspector = _inspector()

    if not inspector.has_table("ingestion_jobs"):
        op.create_table(
            "ingestion_jobs",
            sa.Column("id", sa.UUID(), nullable=False),
            sa.Column("tenant_id", sa.UUID(), nullable=False),
            sa.Column("user_id", sa.UUID(), nullable=False),
            sa.Column("document_id", sa.UUID(), nullable=False),
            sa.Column("document_version", sa.Integer(), nullable=False),
            sa.Column("status", sa.String(length=30), nullable=False),
            sa.Column("attempts", sa.Integer(), nullable=False),
            sa.Column("error_message", sa.Text(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("next_attempt_at", sa.DateTime(timezone=True), nullable=True),
            sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
            sa.ForeignKeyConstraint(["tenant_id"], ["tenants.id"]),
            sa.ForeignKeyConstraint(["user_id"], ["users.id"]),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index("ix_ingestion_jobs_document_id", "ingestion_jobs", ["document_id"])
        op.create_index("ix_ingestion_jobs_status", "ingestion_jobs", ["status"])
        op.create_index(
            "ix_ingestion_jobs_status_next_attempt",
            "ingestion_jobs",
            ["status", "next_attempt_at"],
        )
        op.create_index("ix_ingestion_jobs_tenant_id", "ingestion_jobs", ["tenant_id"])

    columns = {c["name"] for c in inspector.get_columns("document_versions")}
    if "storage_path" not in columns:
        op.add_column(
            "document_versions",
            sa.Column("storage_path", sa.String(length=1024), nullable=True),
        )


def downgrade() -> None:
    op.drop_column("document_versions", "storage_path")
    op.drop_index("ix_ingestion_jobs_tenant_id", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_status_next_attempt", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_status", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_document_id", table_name="ingestion_jobs")
    op.drop_table("ingestion_jobs")
