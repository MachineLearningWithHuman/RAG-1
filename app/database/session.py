"""Compatibility import path.

The engine and session factory live in app.database.connection; some
modules (worker, dependency_health, resilient_repository) import them
from app.database.session. Both paths share the same objects.
"""

from app.database.connection import SessionLocal, engine, get_db

__all__ = ["SessionLocal", "engine", "get_db"]
