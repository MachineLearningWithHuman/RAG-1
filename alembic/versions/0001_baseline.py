"""Baseline: the schema as created by the init_* scripts.

Revision ID: 0001_baseline
Revises:
Create Date: 2026-12-04

Existing databases were built with Base.metadata.create_all() before
Alembic was introduced. This revision changes nothing; mark such a
database with `alembic stamp 0001_baseline`, then `alembic upgrade head`.
"""

revision = "0001_baseline"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
