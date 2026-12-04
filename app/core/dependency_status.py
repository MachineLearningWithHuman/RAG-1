"""In-process availability state of external dependencies.

Updated by real checks (app/core/dependency_checks.py, run by /ready)
and by the query path when a dependency fails (reranker, Ollama).

Every dependency starts as *unknown*: available=False and
last_checked=None. Nothing is reported available until a check or a
successful call has actually seen it working.

This state is per process. With several API workers each process has
its own registry; a multi-worker deployment needs shared monitoring or
health-state infrastructure instead of assuming they all agree.
"""

import threading
from dataclasses import dataclass
from datetime import datetime, timezone

TRACKED_DEPENDENCIES = (
    "postgres",
    "qdrant",
    "ollama",
    "reranker",
    "langsmith",
)


@dataclass
class DependencyStatus:
    name: str
    # Unknown until checked: never assume a dependency is up.
    available: bool = False
    last_checked: datetime | None = None
    # Exception class name only, never exception text (it can contain
    # hosts, credentials or user input). Not exposed by snapshot().
    last_error: str | None = None


class DependencyRegistry:
    def __init__(self):
        # Updated from request worker threads and the readiness probe.
        self._lock = threading.Lock()
        self.dependencies = {
            name: DependencyStatus(name=name)
            for name in TRACKED_DEPENDENCIES
        }

    def update(
        self,
        name: str,
        available: bool,
        error: str | None = None,
    ):
        with self._lock:
            status = self.dependencies[name]
            status.available = available
            status.last_checked = datetime.now(timezone.utc)
            status.last_error = None if available else error

    def is_available(self, name: str) -> bool:
        with self._lock:
            return self.dependencies[name].available

    def last_checked(self, name: str) -> datetime | None:
        with self._lock:
            return self.dependencies[name].last_checked

    def snapshot(self) -> dict:
        with self._lock:
            return {
                name: {
                    "available": status.available,
                    "last_checked": (
                        status.last_checked.isoformat()
                        if status.last_checked else None
                    ),
                }
                for name, status in self.dependencies.items()
            }


dependency_registry = DependencyRegistry()
