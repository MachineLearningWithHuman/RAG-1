"""Alembic environment.

The database URL comes from app.core.config.settings (DATABASE_URL in
.env), so no credentials live in alembic.ini. Every model module is
imported so autogenerate sees the full schema.
"""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from app.core.config import settings
from app.database.connection import Base

# Import every model before autogeneration so Base.metadata is complete.
import app.database.audit_models  # noqa: F401,E402
import app.database.auth_models  # noqa: F401,E402
import app.database.evaluation_models  # noqa: F401,E402
import app.database.feedback_models  # noqa: F401,E402
import app.database.job_models  # noqa: F401,E402
import app.database.models  # noqa: F401,E402
import app.database.session_models  # noqa: F401,E402
import app.database.token_models  # noqa: F401,E402

config = context.config

if not settings.DATABASE_URL:
    raise RuntimeError("DATABASE_URL is missing from your .env file.")

# '%' must be escaped for ConfigParser interpolation.
config.set_main_option("sqlalchemy.url", settings.DATABASE_URL.replace("%", "%%"))

if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
