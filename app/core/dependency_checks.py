"""Real availability probes that feed the dependency registry.

/ready calls refresh_if_stale(): results are cached for
READINESS_CACHE_SECONDS, so frequent readiness polling does not hammer
PostgreSQL, Qdrant or Ollama. The probes run in parallel, each bounded
by its own client timeout.
"""

import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import httpx

from app.core.config import settings
from app.core.dependency_health import check_postgres, check_qdrant
from app.core.dependency_status import dependency_registry

logger = logging.getLogger(__name__)

READINESS_DEPENDENCIES = ("postgres", "qdrant", "ollama")

_refresh_lock = threading.Lock()


def check_ollama() -> bool:
    """Ollama answers its model list within the readiness timeout."""

    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    response = httpx.get(
        f"{base_url.rstrip('/')}/api/tags",
        timeout=settings.READINESS_CHECK_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return True


def _probe(name: str, check) -> None:
    try:
        check()
    except Exception as exc:
        # DependencyUnavailable from dependency_health wraps the real
        # error; record the underlying class name, never its text.
        cause = exc.__cause__ or exc
        logger.warning(
            "Readiness check failed for %s (%s)", name, type(cause).__name__
        )
        dependency_registry.update(name, False, type(cause).__name__)
    else:
        dependency_registry.update(name, True)


def refresh_dependencies(qdrant_client) -> None:
    """Probe PostgreSQL, Qdrant and Ollama now (in parallel)."""

    checks = {
        "postgres": check_postgres,
        "qdrant": lambda: check_qdrant(qdrant_client),
        "ollama": check_ollama,
    }
    with ThreadPoolExecutor(max_workers=len(checks)) as pool:
        for name, check in checks.items():
            pool.submit(_probe, name, check)


def _is_stale(name: str, max_age: timedelta) -> bool:
    checked = dependency_registry.last_checked(name)
    return checked is None or datetime.now(timezone.utc) - checked > max_age


def refresh_if_stale(qdrant_client) -> None:
    """Re-probe when any readiness dependency is unchecked or too old.

    One probe at a time: concurrent callers wait for it and then reuse
    its fresh result.
    """

    max_age = timedelta(seconds=settings.READINESS_CACHE_SECONDS)

    if not any(_is_stale(n, max_age) for n in READINESS_DEPENDENCIES):
        return

    with _refresh_lock:
        if any(_is_stale(n, max_age) for n in READINESS_DEPENDENCIES):
            refresh_dependencies(qdrant_client)
