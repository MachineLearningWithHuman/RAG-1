"""LangSmith tracing configuration and trace metadata.

Tracing itself is switched on by the environment (LANGSMITH_TRACING,
LANGSMITH_API_KEY, LANGSMITH_PROJECT, LANGSMITH_ENDPOINT): LangChain
runs and @traceable functions pick it up when they execute. This
module validates that configuration and applies the content policy.

Content policy: with tracing on, LangChain runs record their full
inputs and outputs, i.e. user questions, retrieved document text and
answers. Unless LANGSMITH_HIDE_CONTENT=false, inputs and outputs of
every run are hidden (LANGSMITH_HIDE_INPUTS / LANGSMITH_HIDE_OUTPUTS);
names, tags, metadata, timings and errors are still recorded, which is
what latency and failure debugging needs. Set
LANGSMITH_HIDE_CONTENT=false only for synthetic or approved data.

Trace metadata never contains credentials, document text, questions
or raw tenant IDs: tenants appear as an opaque, keyed reference.
"""

import hashlib
import hmac
import os

from dotenv import load_dotenv

load_dotenv()

APP_VERSION = os.getenv("APP_VERSION", "0.1.0")
ENVIRONMENT = os.getenv("APP_ENV") or os.getenv("APP_ENVIRONMENT", "development")


def _flag(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


def validate_langsmith_config() -> dict:
    """Check the tracing configuration and apply the content policy.

    Call before the first traced run: the LangSmith client reads the
    HIDE_* variables once, when it is created.
    """

    tracing_enabled = _flag("LANGSMITH_TRACING", "false")
    api_key = os.getenv("LANGSMITH_API_KEY")
    project = os.getenv(
        "LANGSMITH_PROJECT",
        "enterprise-rag-dev"
    )
    hide_content = _flag("LANGSMITH_HIDE_CONTENT", "true")

    if tracing_enabled and not api_key:
        raise RuntimeError(
            "LangSmith tracing enabled but API key is missing"
        )

    if tracing_enabled and hide_content:
        # setdefault: an explicit LANGSMITH_HIDE_INPUTS/OUTPUTS wins.
        os.environ.setdefault("LANGSMITH_HIDE_INPUTS", "true")
        os.environ.setdefault("LANGSMITH_HIDE_OUTPUTS", "true")

    return {
        "enabled": tracing_enabled,
        "project": project,
        "hide_content": hide_content,
    }


def tenant_reference(tenant_id) -> str:
    """A stable, opaque tenant label for traces.

    Keyed (HMAC with a key derived from JWT_SECRET_KEY), so it cannot be
    reversed by hashing known tenant IDs. Equal tenants get equal labels,
    so traces can still be grouped per tenant.
    """

    secret = os.getenv("JWT_SECRET_KEY", "")
    key = hashlib.sha256(f"langsmith-tenant-ref:{secret}".encode()).digest()
    digest = hmac.new(key, str(tenant_id).encode(), hashlib.sha256).hexdigest()
    return f"tenant-{digest[:16]}"


def rag_trace_metadata(
    *,
    tenant_id,
    llm_model: str,
    prompt_version: str,
    retrieval_config: dict,
    dataset_version: str | None = None,
) -> dict:
    """Metadata for one RAG request's root trace (no content, no IDs)."""

    metadata = {
        "environment": ENVIRONMENT,
        "app_version": APP_VERSION,
        "model": llm_model,
        "embedding_model": os.getenv("EMBEDDING_MODEL", "nomic-embed-text"),
        "reranker": os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        "prompt_version": prompt_version,
        "tenant_ref": tenant_reference(tenant_id),
        **{f"retrieval_{key}": value for key, value in retrieval_config.items()},
    }
    if dataset_version:
        metadata["dataset_version"] = dataset_version
    return metadata


def rag_trace_tags(retrieval_config: dict) -> list[str]:
    tags = ["rag", ENVIRONMENT]
    for flag, tag in (
        ("enable_query_rewriting", "query-rewriting"),
        ("enable_routing", "routing"),
        ("enable_reranking", "cross-encoder"),
        ("enable_compression", "compression"),
    ):
        if retrieval_config.get(flag):
            tags.append(tag)
    tags.append(f"{retrieval_config.get('default_strategy', 'hybrid')}-retrieval")
    return tags
