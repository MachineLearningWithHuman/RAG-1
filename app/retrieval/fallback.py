"""Reranker fallback: serve hybrid-ranked results if reranking fails.

Query -> hybrid retrieval -> cross-encoder reranking -> context -> LLM.
If the cross-encoder is unavailable, the hybrid (RRF) ranking is still
a usable ordering, so the query is answered from it instead of failing.

Only reranker outages are caught:
- retrieval runs outside the try, so a Qdrant or PostgreSQL failure
  propagates and is never reported as a reranking problem;
- ValueError, TypeError, KeyError, AttributeError (bad input or a bug)
  and NotImplementedError / RecursionError propagate.
"""

import logging

from app.core.dependency_status import dependency_registry
from app.observability.metrics import COMPRESSION_FALLBACKS, RERANK_FALLBACKS

logger = logging.getLogger(__name__)

RERANKED = "hybrid_rrf + cross_encoder"
HYBRID_ONLY = "hybrid_rrf"

# What a cross-encoder outage looks like: torch / onnx runtime errors
# (RuntimeError, including CUDA and out-of-memory errors), MemoryError,
# a model file that cannot be loaded or downloaded (OSError, which also
# covers ConnectionError and TimeoutError) and a missing backend
# (ImportError).
RERANKER_FAILURES = (RuntimeError, MemoryError, OSError, ImportError)

# RuntimeError subclasses that mean a bug, not an outage.
_PROGRAMMING_ERRORS = (NotImplementedError, RecursionError)


def rerank_with_fallback(reranker, query, candidates, k=5) -> dict:
    """Rerank already-retrieved candidates, or fall back to their
    hybrid order when the reranker fails.

    `reranker.rerank(query, candidates, final_k=k)` must score the given
    candidates (RAGReranker.rerank accepts them as its second argument).
    """

    if k < 1:
        raise ValueError("k must be positive.")

    if not candidates:
        return {
            "documents": [],
            "retrieval_method": RERANKED,
            "fallback_used": False,
        }

    try:
        documents = reranker.rerank(query, candidates, final_k=k)

    except _PROGRAMMING_ERRORS:
        raise

    except RERANKER_FAILURES as exc:
        # The query text is not logged.
        logger.warning(
            "Reranking unavailable (%s); using hybrid ranking",
            type(exc).__name__,
            exc_info=True,
        )
        dependency_registry.update("reranker", False, type(exc).__name__)
        RERANK_FALLBACKS.inc()
        return {
            # The retriever's order is the hybrid ranking.
            "documents": candidates[:k],
            "retrieval_method": HYBRID_ONLY,
            "fallback_used": True,
        }

    dependency_registry.update("reranker", True)
    return {
        "documents": documents,
        "retrieval_method": RERANKED,
        "fallback_used": False,
    }


def retrieve_with_fallback(
    hybrid_retriever,
    reranker,
    query,
    k=5,
    *,
    candidate_k=10,
    tenant_id=None,
) -> dict:
    """Hybrid retrieval, then reranking with a hybrid-only fallback.

    tenant_id is forwarded to the retriever. The real HybridRetriever
    requires it (it must come from the authenticated user), so leaving
    it out fails instead of searching without a tenant filter.
    """

    retrieve_kwargs = {"k": max(candidate_k, k)}
    if tenant_id is not None:
        retrieve_kwargs["tenant_id"] = tenant_id

    # Outside the try: retrieval failures are not reranker failures.
    candidates = hybrid_retriever.retrieve(query, **retrieve_kwargs)

    return rerank_with_fallback(reranker, query, candidates, k)


def compress_with_fallback(compressor, query, documents) -> tuple[list[dict], bool]:
    """(documents, compressed): query-relevant sentences of each chunk,
    or the chunks unchanged when compression is off, fails, or would
    leave nothing to answer from.

    Compression only trims context; every kept document is a copy of
    the original chunk with its metadata (source, document_id,
    document_version, chunk_index, _id), so citations still point at
    the original chunk.
    """

    if compressor is None or not documents:
        return documents, False

    try:
        compressed = compressor.compress(query, documents)

    except _PROGRAMMING_ERRORS:
        raise

    except RERANKER_FAILURES as exc:
        logger.warning(
            "Context compression unavailable (%s); using full chunks",
            type(exc).__name__,
        )
        COMPRESSION_FALLBACKS.labels(reason="error").inc()
        return documents, False

    if not compressed:
        # Every sentence was too short or over budget: answering from
        # nothing would be worse than answering from full chunks.
        COMPRESSION_FALLBACKS.labels(reason="empty").inc()
        return documents, False

    return compressed, True
