"""Secrets from files (Docker / orchestrator-managed secrets).

For each NAME below, when NAME is unset and NAME_FILE names a file,
NAME is set from that file's contents. Runs when the `app` package is
imported, before any module reads its settings.

DATABASE_URL may leave out the password: with POSTGRES_PASSWORD (or
POSTGRES_PASSWORD_FILE) set, the password is inserted into the URL, so
the connection string itself holds no credential.
"""

import os
from pathlib import Path

SECRET_NAMES = (
    "JWT_SECRET_KEY",
    "POSTGRES_PASSWORD",
    "LANGSMITH_API_KEY",
    "METRICS_BEARER_TOKEN",
)


def load_secret_files(environ=os.environ) -> None:
    for name in SECRET_NAMES:
        path = environ.get(f"{name}_FILE")
        if path and not environ.get(name):
            value = Path(path).read_text(encoding="utf-8").strip()
            if not value:
                raise RuntimeError(f"{name}_FILE points to an empty file.")
            environ[name] = value

    url, password = environ.get("DATABASE_URL"), environ.get("POSTGRES_PASSWORD")
    if url and password:
        from sqlalchemy.engine import make_url

        parsed = make_url(url)
        if parsed.password is None:
            environ["DATABASE_URL"] = parsed.set(password=password).render_as_string(
                hide_password=False
            )
