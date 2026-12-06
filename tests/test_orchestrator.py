"""AdvancedRetrievalOrchestrator: stage order, failure behaviour,
tenant handling, bounded concurrency and telemetry. Components are
stubs; the real retrievers' tenant filters are covered in
tests/security and tests/test_metadata_filter.py."""

import threading
import time
from dataclasses import replace
from unittest.mock import Mock

import pytest

from app.core.exceptions import DependencyUnavailable
from app.retrieval.multi_query_retriever import MultiQueryRetriever
from app.retrieval.orchestration_config import RetrievalConfig
from app.retrieval.orchestrator import (
    AdvancedRetrievalOrchestrator,
    bound_context,
    format_history,
)
from app.retrieval.retrieval_dispatcher import RetrievalDispatcher
from app.retrieval.router_schema import QueryRoute, RetrievalStrategy
from app.retrieval.schemas import RetrievalResponse, RetrievedDocument

TENANT = "00000000-0000-0000-0000-00000000000a"
OTHER = "00000000-0000-0000-0000-00000000000b"
QUESTION = "What does it use for forecasting?"
REWRITTEN = "forecasting algorithm used by the inventory system"


def hit(index, tenant=TENANT, content=None, **extra):
    return {
        "rank": index + 1,
        "score": 1.0 - index / 10,
        "content": content or f"Chunk {index} about demand forecasting with LightGBM.",
        "metadata": {
            "tenant_id": tenant, "source": f"doc{index}.txt", "chunk_index": index,
            "document_id": f"d{index}", "document_version": 1, "_id": f"point-{index}",
        },
        **extra,
    }


def route(strategy, method="llm"):
    return QueryRoute(strategy=strategy, reason="test", complexity="simple"), method


@pytest.fixture
def parts():
    rewriter = Mock()
    rewriter.rewrite.return_value = REWRITTEN

    router = Mock()
    router.route_with_method.return_value = route(RetrievalStrategy.HYBRID)

    dispatcher = Mock()
    dispatcher.retrieve.side_effect = lambda question, r, *, tenant_id, k, search_query: {
        "results": [hit(i) for i in range(k)],
        "strategy": r.strategy.value, "routing_reason": r.reason,
        "document": None, "fallback": None, "queries": [search_query],
    }

    reranker = Mock()
    reranker.rerank.side_effect = lambda q, candidates, final_k: [
        {**c, "rerank_score": 5.0 - i} for i, c in enumerate(reversed(candidates))
    ][:final_k]

    compressor = Mock()
    compressor.compress.side_effect = lambda q, docs: [
        {**d, "content": d["content"][:20], "compression": {"strategy": "sentences"}} for d in docs
    ]

    hybrid = Mock()
    hybrid.retrieve.side_effect = lambda q, k, tenant_id: [hit(i) for i in range(k)]

    return dict(
        hybrid_retriever=hybrid, query_rewriter=rewriter, query_router=router,
        retrieval_dispatcher=dispatcher, reranker=reranker, compressor=compressor,
    )


def orchestrator(parts, **config):
    return AdvancedRetrievalOrchestrator(RetrievalConfig(retrieval_k=5, **config), **parts)


# Stage order and the internal contract ---------------------------------

def test_full_pipeline_uses_rewritten_query_and_returns_the_contract(parts):
    response = orchestrator(parts).retrieve(QUESTION, TENANT)

    assert isinstance(response, RetrievalResponse)
    assert response.query == QUESTION
    assert response.rewritten_query == REWRITTEN
    assert response.strategy == "hybrid"

    # Routing sees the original question (it may name a document);
    # retrieval, reranking and compression use the rewritten query.
    parts["query_router"].route_with_method.assert_called_once_with(QUESTION)
    call = parts["retrieval_dispatcher"].retrieve.call_args
    assert call.args[0] == QUESTION and call.kwargs["search_query"] == REWRITTEN
    assert call.kwargs["tenant_id"] == TENANT and call.kwargs["k"] == 5
    assert parts["reranker"].rerank.call_args.args[0] == REWRITTEN
    assert parts["compressor"].compress.call_args.args[0] == REWRITTEN

    assert response.candidates_retrieved == 5
    assert response.final_context_count == len(response.documents) == 3
    document = response.documents[0]
    assert isinstance(document, RetrievedDocument)
    assert document.id == "point-4"                # original chunk ID kept
    assert document.rerank_score == 5.0
    assert document.retrieval_score == pytest.approx(0.6)
    assert document.compression == {"strategy": "sentences"}

    meta = response.retrieval_metadata
    assert meta["retrieval_method"] == "hybrid_rrf + cross_encoder + compression"
    assert meta["llm_calls"] == 2                  # rewrite + LLM routing
    for stage in ("rewrite", "routing", "retrieval", "reranking", "compression"):
        assert meta[f"{stage}_ms"] >= 0


def test_history_reaches_the_rewriter_bounded():
    history = [{"role": "user", "content": f"turn {i}"} for i in range(10)]

    text = format_history(history)

    assert text.splitlines() == [f"user: turn {i}" for i in range(4, 10)]  # last 6 turns
    assert len(format_history(["x" * 10_000])) <= 4000


def test_history_is_passed_as_rewriting_context(parts):
    orchestrator(parts).retrieve(
        QUESTION, TENANT,
        history=[{"role": "user", "content": "Tell me about LightGBM"},
                 {"role": "assistant", "content": "LightGBM is used [S1]."}],
    )

    assert parts["query_rewriter"].rewrite.call_args.kwargs["context"] == (
        "user: Tell me about LightGBM\nassistant: LightGBM is used [S1]."
    )


# Failure handling (section 11) ------------------------------------------

def test_rewriting_failure_searches_the_original_question(parts):
    parts["query_rewriter"].rewrite.side_effect = RuntimeError("ollama down")

    response = orchestrator(parts).retrieve(QUESTION, TENANT)

    assert response.rewritten_query is None
    assert parts["retrieval_dispatcher"].retrieve.call_args.kwargs["search_query"] == QUESTION


def test_router_failure_uses_the_configured_default(parts):
    parts["query_router"].route_with_method.return_value = route(RetrievalStrategy.HYBRID, "fallback")

    response = orchestrator(parts, default_strategy="dense").retrieve(QUESTION, TENANT)

    assert response.strategy == "dense"


def test_multi_query_disabled_runs_hybrid(parts):
    parts["query_router"].route_with_method.return_value = route(RetrievalStrategy.MULTI_QUERY)

    response = orchestrator(parts, enable_multi_query=False).retrieve(QUESTION, TENANT)

    assert response.strategy == "hybrid"
    assert response.retrieval_metadata["routing_method"] == "llm:multi_query_disabled"


def test_reranker_failure_keeps_retrieval_ranking(parts):
    parts["reranker"].rerank.side_effect = RuntimeError("CUDA error")

    response = orchestrator(parts).retrieve(QUESTION, TENANT)

    assert [d.id for d in response.documents] == ["point-0", "point-1", "point-2"]
    assert response.retrieval_metadata["rerank_fallback_used"] is True


def test_compression_failure_keeps_bounded_reranked_context(parts):
    parts["compressor"].compress.side_effect = RuntimeError("model error")
    parts["hybrid_retriever"].retrieve.side_effect = None

    response = orchestrator(parts, max_context_chars=110).retrieve(QUESTION, TENANT)

    assert response.retrieval_metadata["compressed"] is False
    assert sum(len(d.content) for d in response.documents) <= 110
    assert len(response.documents) == 2           # 3rd chunk exceeds the budget


def test_no_evidence_returns_no_documents(parts):
    parts["retrieval_dispatcher"].retrieve.side_effect = lambda *a, **kw: {
        "results": [], "strategy": "hybrid", "routing_reason": "", "document": None,
        "fallback": None, "queries": [],
    }

    response = orchestrator(parts).retrieve(QUESTION, TENANT)

    assert response.documents == [] and response.candidates_retrieved == 0
    parts["reranker"].rerank.assert_not_called()


def test_outage_fails_closed_without_an_unfiltered_retry(parts):
    parts["retrieval_dispatcher"].retrieve.side_effect = DependencyUnavailable("PostgreSQL")

    with pytest.raises(DependencyUnavailable):
        orchestrator(parts).retrieve(QUESTION, TENANT)

    parts["hybrid_retriever"].retrieve.assert_not_called()


def test_foreign_tenant_chunks_never_reach_reranking(parts):
    parts["retrieval_dispatcher"].retrieve.side_effect = lambda *a, **kw: {
        "results": [hit(0), hit(1, tenant=OTHER), hit(2, tenant=None)],
        "strategy": "hybrid", "routing_reason": "", "document": None,
        "fallback": None, "queries": [QUESTION],
    }

    response = orchestrator(parts).retrieve(QUESTION, TENANT)

    reranked = parts["reranker"].rerank.call_args.args[1]
    assert [c["metadata"]["tenant_id"] for c in reranked] == [TENANT]
    assert [d.metadata["tenant_id"] for d in response.documents] == [TENANT]


# Ablation switches -------------------------------------------------------

def test_every_component_can_be_switched_off(parts):
    response = orchestrator(
        parts, enable_query_rewriting=False, enable_routing=False,
        enable_reranking=False, enable_compression=False,
    ).retrieve(QUESTION, TENANT)

    parts["query_rewriter"].rewrite.assert_not_called()
    parts["query_router"].route_with_method.assert_not_called()
    parts["reranker"].rerank.assert_not_called()
    parts["compressor"].compress.assert_not_called()
    # Default strategy without a router: the dispatcher still applies it.
    assert parts["retrieval_dispatcher"].retrieve.call_args.args[1].strategy == RetrievalStrategy.HYBRID
    assert response.retrieval_metadata["retrieval_method"] == "hybrid_rrf"
    assert response.retrieval_metadata["llm_calls"] == 0


def test_without_a_dispatcher_hybrid_is_searched_directly(parts):
    parts["retrieval_dispatcher"] = None

    response = orchestrator(parts, enable_routing=False).retrieve(QUESTION, TENANT)

    parts["hybrid_retriever"].retrieve.assert_called_once_with(REWRITTEN, k=5, tenant_id=TENANT)
    assert response.strategy == "hybrid"


@pytest.mark.parametrize("changes", [
    {"rerank_k": 0}, {"max_parallel_queries": 0}, {"default_strategy": "multi_query"},
])
def test_config_is_validated(changes):
    with pytest.raises(ValueError):
        replace(RetrievalConfig(), **changes)


# Dispatcher: sparse fallback, RRF scores --------------------------------

def make_dispatcher(**config):
    dense, sparse, hybrid, multi = Mock(), Mock(), Mock(), Mock()
    return RetrievalDispatcher(dense, sparse, hybrid, multi, RetrievalConfig(**config))


def test_sparse_failure_falls_back_to_dense_in_the_same_tenant():
    dispatcher = make_dispatcher()
    dispatcher.sparse.retrieve.side_effect = OSError("BM25 model files missing")
    dispatcher.dense.retrieve.return_value = [hit(0)]

    out = dispatcher.retrieve("Find SKU-1", route(RetrievalStrategy.SPARSE)[0], tenant_id=TENANT)

    dispatcher.dense.retrieve.assert_called_once_with("Find SKU-1", k=10, tenant_id=TENANT)
    assert out["strategy"] == "dense" and out["fallback"] == "sparse_to_dense"


def test_sparse_outage_is_not_masked():
    dispatcher = make_dispatcher()
    dispatcher.sparse.retrieve.side_effect = DependencyUnavailable("Qdrant retrieval")

    with pytest.raises(DependencyUnavailable):
        dispatcher.retrieve("Find SKU-1", route(RetrievalStrategy.SPARSE)[0], tenant_id=TENANT)
    dispatcher.dense.retrieve.assert_not_called()


def test_rrf_score_is_kept_apart_from_the_retrieval_score():
    dispatcher = make_dispatcher(multi_query_k=7, rrf_constant=60)
    dispatcher.multi_query.query_generator.generate.return_value = ["q", "v1"]
    dispatcher.multi_query.retrieve.return_value = [
        {"query": "q", "documents": [hit(0), hit(1)]},
        {"query": "v1", "documents": [hit(1)]},
    ]

    out = dispatcher.retrieve("q", route(RetrievalStrategy.MULTI_QUERY)[0], tenant_id=TENANT, k=5)

    assert dispatcher.multi_query.retrieve.call_args.kwargs["k"] == 7
    top = out["results"][0]
    assert top["metadata"]["chunk_index"] == 1     # found by both queries
    assert top["rrf_score"] == pytest.approx(1 / 62 + 1 / 61)
    assert top["score"] == pytest.approx(0.9)       # Qdrant score untouched
    document = RetrievedDocument.from_hit(top)
    assert document.fusion_score == top["rrf_score"] and document.retrieval_score == top["score"]


# Bounded concurrency -----------------------------------------------------

def test_multi_query_runs_concurrently_but_bounded():
    active = {"now": 0, "peak": 0}
    lock = threading.Lock()

    def slow_search(query, k, tenant_id):
        assert tenant_id == TENANT
        with lock:
            active["now"] += 1
            active["peak"] = max(active["peak"], active["now"])
        time.sleep(0.05)
        with lock:
            active["now"] -= 1
        return [{"content": query, "metadata": {}}]

    hybrid = Mock()
    hybrid.retrieve.side_effect = slow_search
    retriever = MultiQueryRetriever(hybrid, Mock(), max_parallel_queries=2)
    queries = [f"q{i}" for i in range(6)]

    started = time.perf_counter()
    result_sets = retriever.retrieve("q", tenant_id=TENANT, queries=queries)
    elapsed = time.perf_counter() - started

    assert [r["query"] for r in result_sets] == queries     # order preserved
    assert active["peak"] == 2                              # never more than the bound
    assert elapsed < 6 * 0.05                               # faster than sequential


# Telemetry ---------------------------------------------------------------

def test_log_line_has_counts_and_latency_but_no_text(parts, caplog):
    caplog.set_level("INFO", logger="app.retrieval.orchestrator")

    orchestrator(parts).retrieve("Salary of employee 4711?", TENANT)

    record = next(r for r in caplog.records if r.getMessage() == "retrieval_completed")
    assert record.fields["selected_strategy"] == "hybrid"
    assert record.fields["tenant_id"] == TENANT
    assert "retrieval_ms" in record.fields
    assert "4711" not in str(record.fields)
    assert REWRITTEN not in str(record.fields)
