"""Tell retrieval outages apart from bugs and bad input.

Retrieval touches three services: PostgreSQL (active versions),
Ollama (query embedding) and Qdrant (search). Their connection
failures, timeouts and server errors become DependencyUnavailable
(HTTP 503 from /query). Anything else propagates unchanged.
"""

from qdrant_client.http.exceptions import (
    ResponseHandlingException,
    UnexpectedResponse,
)
from sqlalchemy.exc import OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from app.generation_service import is_ollama_outage


def is_postgres_outage(exc: BaseException) -> bool:
    # OperationalError: connection refused or lost, server shut down.
    # PoolTimeoutError: no pooled connection became free in time.
    return isinstance(exc, (OperationalError, PoolTimeoutError))


def is_qdrant_outage(exc: BaseException) -> bool:
    # ResponseHandlingException wraps transport errors (refused,
    # timeout). A 4xx UnexpectedResponse is a bad request, not an outage.
    if isinstance(exc, ResponseHandlingException):
        return True
    if isinstance(exc, UnexpectedResponse):
        return exc.status_code is not None and exc.status_code >= 500
    return False


def classify_retrieval_outage(exc: BaseException) -> str | None:
    """Registry name of the failed dependency, or None if not an outage."""

    if is_postgres_outage(exc):
        return "postgres"
    if is_qdrant_outage(exc):
        return "qdrant"
    if is_ollama_outage(exc):
        return "ollama"
    return None
