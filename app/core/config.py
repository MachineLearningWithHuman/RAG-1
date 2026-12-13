"""Typed runtime settings read from the environment (.env)."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _positive_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default

    try:
        value = int(raw)
    except ValueError:
        raise RuntimeError(f"{name} must be an integer, got {raw!r}.") from None

    if value <= 0:
        raise RuntimeError(f"{name} must be greater than 0, got {value}.")

    return value


def _optional_positive_int(name: str) -> int | None:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return None
    return _positive_int(name, 0)


_APP_ENV = (os.getenv("APP_ENV") or os.getenv("APP_ENVIRONMENT") or "development").strip().lower()


def _optional_float(name: str) -> float | None:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return None
    try:
        value = float(raw)
    except ValueError:
        raise RuntimeError(f"{name} must be a number, got {raw!r}.") from None
    if value < 0:
        raise RuntimeError(f"{name} must not be negative, got {value}.")
    return value


@dataclass(frozen=True)
class Settings:
    # Deployment stage: development, staging or production. Each stage
    # has its own configuration file (deployment/env/<stage>.env).
    APP_ENV: str = _APP_ENV
    DEBUG: bool = _APP_ENV == "development"
    LOG_LEVEL: str = os.getenv("LOG_LEVEL") or ("DEBUG" if _APP_ENV == "development" else "INFO")

    # Ollama server and the chat model used for generation and query
    # rewriting (same env variables the older modules read directly).
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    # GENERATOR_MODEL is the deployment name; LLM_MODEL is still read.
    LLM_MODEL: str = os.getenv("GENERATOR_MODEL") or os.getenv("LLM_MODEL", "llama3.1:8b")

    # Query rewriting before retrieval: one extra LLM call per /query.
    # The rewritten query drives retrieval and reranking only; the
    # answer is generated from the original question.
    QUERY_REWRITE_ENABLED: bool = os.getenv(
        "QUERY_REWRITE_ENABLED", "true"
    ).strip().lower() in ("1", "true", "yes", "on")
    QUERY_REWRITE_TIMEOUT_SECONDS: int = _positive_int(
        "QUERY_REWRITE_TIMEOUT_SECONDS", 30
    )

    # Query routing: pick dense, sparse, hybrid, multi-query or
    # metadata-filtered retrieval per question. Rules decide clear
    # cases; ambiguous ones cost one extra LLM call. Off by default:
    # evaluate it first (python -m app.evaluation.evaluate_routing).
    QUERY_ROUTING_ENABLED: bool = os.getenv(
        "QUERY_ROUTING_ENABLED", "false"
    ).strip().lower() in ("1", "true", "yes", "on")
    QUERY_ROUTING_TIMEOUT_SECONDS: int = _positive_int(
        "QUERY_ROUTING_TIMEOUT_SECONDS", 30
    )

    # Contextual compression after reranking: keep only the sentences of
    # each chunk most relevant to the query, within a character budget.
    # Uses the reranker's cross-encoder (no extra model in memory).
    CONTEXT_COMPRESSION_ENABLED: bool = os.getenv(
        "CONTEXT_COMPRESSION_ENABLED", "true"
    ).strip().lower() in ("1", "true", "yes", "on")
    COMPRESSION_MAX_SENTENCES_PER_DOC: int = _positive_int(
        "COMPRESSION_MAX_SENTENCES_PER_DOC", 4
    )
    COMPRESSION_MAX_TOTAL_CHARS: int = _positive_int(
        "COMPRESSION_MAX_TOTAL_CHARS", 6000
    )

    # Replace an answer that cites no supplied source ([S1], [S2], ...)
    # or cites one that does not exist with the abstention message.
    REQUIRE_CITATIONS: bool = os.getenv(
        "REQUIRE_CITATIONS", "true"
    ).strip().lower() in ("1", "true", "yes", "on")

    # Personal information (app/security/pii.py). Query time: retrieved
    # chunks are redacted before the LLM sees them and the answer before
    # it is returned. Ingestion: parsed text is redacted before it is
    # embedded and stored, so new uploads never put PII into Qdrant.
    PII_REDACTION_ENABLED: bool = os.getenv(
        "PII_REDACTION_ENABLED", "true"
    ).strip().lower() in ("1", "true", "yes", "on")
    PII_REDACT_AT_INGESTION: bool = os.getenv(
        "PII_REDACT_AT_INGESTION", "true"
    ).strip().lower() in ("1", "true", "yes", "on")

    # Hosted-model prices (USD per million tokens) for cost estimates.
    # Leave unset for local models (Ollama): no per-token price exists.
    LLM_PRICE_INPUT_USD_PER_MTOK: float | None = _optional_float("LLM_PRICE_INPUT_USD_PER_MTOK")
    LLM_PRICE_OUTPUT_USD_PER_MTOK: float | None = _optional_float("LLM_PRICE_OUTPUT_USD_PER_MTOK")

    # Models recorded in traces, evaluation reports and release manifests.
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    RERANKER_MODEL: str = os.getenv(
        "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    # RAGAS judge (offline evaluation only). Defaults to the generator
    # model; a different judge makes scores incomparable with earlier
    # runs, so it is part of the reproducibility snapshot.
    RAGAS_JUDGE_MODEL: str = (
        os.getenv("RAGAS_JUDGE_MODEL")
        or os.getenv("GENERATOR_MODEL")
        or os.getenv("LLM_MODEL", "llama3.1:8b")
    )
    RAGAS_JUDGE_MAX_TOKENS: int = _positive_int("RAGAS_JUDGE_MAX_TOKENS", 1024)
    RAGAS_JUDGE_TIMEOUT_SECONDS: int = _positive_int("RAGAS_JUDGE_TIMEOUT_SECONDS", 300)

    QDRANT_URL: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    # Seconds before a Qdrant request fails instead of hanging the API.
    QDRANT_TIMEOUT_SECONDS: int = _positive_int("QDRANT_TIMEOUT_SECONDS", 10)
    # Seconds before an Ollama LLM call fails; generation is slow, so
    # keep this well above the Qdrant timeout.
    OLLAMA_TIMEOUT_SECONDS: int = _positive_int("OLLAMA_TIMEOUT_SECONDS", 60)

    DATABASE_URL: str | None = os.getenv("DATABASE_URL")
    # Seconds to wait for a new PostgreSQL connection (libpq connect_timeout).
    POSTGRES_CONNECT_TIMEOUT_SECONDS: int = _positive_int(
        "POSTGRES_CONNECT_TIMEOUT_SECONDS", 5
    )

    # Overall time budget for one /query request (retrieval, reranking
    # and generation). Keep it above OLLAMA_TIMEOUT_SECONDS.
    QUERY_DEADLINE_SECONDS: int = _positive_int("QUERY_DEADLINE_SECONDS", 90)

    # Durable storage for uploaded files, read later by the ingestion
    # worker. Relative paths resolve against the project root.
    UPLOAD_STORAGE_DIR: str = os.getenv("UPLOAD_STORAGE_DIR", "data/uploads")

    # Ingestion worker: a job's lease is renewed by a heartbeat while it
    # is processed; a job whose lease expires (worker crashed) is picked
    # up again. Attempts include crash recoveries.
    INGESTION_MAX_ATTEMPTS: int = _positive_int("INGESTION_MAX_ATTEMPTS", 3)
    INGESTION_LEASE_SECONDS: int = _positive_int("INGESTION_LEASE_SECONDS", 120)
    INGESTION_POLL_SECONDS: int = _positive_int("INGESTION_POLL_SECONDS", 2)
    INGESTION_RETRY_BASE_SECONDS: int = _positive_int(
        "INGESTION_RETRY_BASE_SECONDS", 30
    )

    # /ready: timeout of the Ollama probe, and how long probe results
    # are reused before PostgreSQL, Qdrant and Ollama are checked again.
    READINESS_CHECK_TIMEOUT_SECONDS: int = _positive_int(
        "READINESS_CHECK_TIMEOUT_SECONDS", 3
    )
    READINESS_CACHE_SECONDS: int = _positive_int("READINESS_CACHE_SECONDS", 10)

    # /metrics access. With a token, scrapers must send
    # "Authorization: Bearer <token>". Without one, only clients on this
    # machine (loopback) may read /metrics.
    METRICS_BEARER_TOKEN: str | None = os.getenv("METRICS_BEARER_TOKEN") or None

    # Port for an ingestion worker's own /metrics (prometheus_client
    # HTTP server). Unset: the worker exposes no metrics. Each worker
    # on one host needs its own port (--metrics-port overrides this).
    INGESTION_WORKER_METRICS_PORT: int | None = _optional_positive_int(
        "INGESTION_WORKER_METRICS_PORT"
    )
    # Loopback by default; set to the address your Prometheus reaches,
    # and firewall the port to the monitoring network.
    INGESTION_WORKER_METRICS_HOST: str = os.getenv(
        "INGESTION_WORKER_METRICS_HOST", "127.0.0.1"
    )


settings = Settings()


# Validate LangSmith tracing and apply its content policy before any
# traced run starts: the LangSmith client reads LANGSMITH_HIDE_* once.
# Raises at import when tracing is on without an API key.
from app.observability.langsmith_config import validate_langsmith_config  # noqa: E402

LANGSMITH = validate_langsmith_config()
