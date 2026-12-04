"""Prometheus metrics, defined once for the API and the ingestion worker.

Labels are low-cardinality on purpose: route templates, HTTP methods
and status codes, pipeline stages, job outcomes and dependency names.
Never use user IDs, tenant IDs, document IDs or query text as labels.

Metrics are process-local. Each API process and each worker exposes
its own values; Prometheus scrapes them per instance (sum across
instances in queries), or use prometheus_client multiprocess mode when
running several processes behind one port.
"""

from prometheus_client import Counter, Gauge, Histogram

# Slow paths (LLM generation, /query) run for tens of seconds, beyond
# the default buckets' 10 s maximum.
_SLOW_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60, 90, 120)
_INGESTION_BUCKETS = (1, 2.5, 5, 10, 30, 60, 120, 300, 600, 1200)

# API --------------------------------------------------------------------

HTTP_REQUESTS = Counter(
    "rag_http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
)

HTTP_REQUEST_DURATION = Histogram(
    "rag_http_request_duration_seconds",
    "HTTP request latency",
    ["endpoint"],
    buckets=_SLOW_BUCKETS,
)

# RAG pipeline -----------------------------------------------------------

RETRIEVAL_DURATION = Histogram(
    "rag_retrieval_duration_seconds",
    "Hybrid retrieval latency",
)

RERANK_DURATION = Histogram(
    "rag_rerank_duration_seconds",
    "Cross encoder reranking latency",
)

GENERATION_DURATION = Histogram(
    "rag_generation_duration_seconds",
    "LLM generation latency",
    buckets=_SLOW_BUCKETS,
)

RAG_ERRORS = Counter(
    "rag_pipeline_errors_total",
    "RAG pipeline failures",
    ["stage"],  # retrieval | rerank | generation
)

RERANK_FALLBACKS = Counter(
    "rag_rerank_fallbacks_total",
    "Queries answered from hybrid ranking because the reranker failed",
)

# Ingestion worker -------------------------------------------------------

INGESTION_JOBS = Counter(
    "rag_ingestion_jobs_total",
    "Ingestion jobs processed, by outcome",
    ["status"],  # completed | failed | retrying | lost
)

INGESTION_DURATION = Histogram(
    "rag_ingestion_job_duration_seconds",
    "Time to process one ingestion job attempt",
    buckets=_INGESTION_BUCKETS,
)

# Queue and dependencies (set from PostgreSQL / the registry on scrape) ---

QUEUE_DEPTH = Gauge(
    "rag_ingestion_queue_depth",
    "Ingestion jobs by state (counted in PostgreSQL across all workers)",
    ["status"],  # queued | retrying | processing
)

DEPENDENCY_UP = Gauge(
    "rag_dependency_up",
    "1 if the dependency was available at its last check, else 0",
    ["dependency"],
)
