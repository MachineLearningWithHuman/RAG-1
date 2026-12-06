"""Advanced retrieval orchestration.

    question (+ conversation history)
      -> query rewriting          standalone search query
      -> routing                  dense | sparse | hybrid | multi_query | metadata_filtered
      -> retrieval                via RetrievalDispatcher (multi-query + RRF inside)
      -> tenant check             drop anything not the caller's tenant
      -> cross-encoder reranking  retrieval_k candidates -> rerank_k
      -> contextual compression   query-relevant sentences
      -> context budget           max_context_chars, always enforced
      -> RetrievalResponse        documents + per-stage telemetry

Generation is NOT done here: RAGGeneration sends the ORIGINAL question
and these documents to the LLM and enforces citations and abstention.

Failure behaviour (a fallback never bypasses the tenant and
active-version filters, which live inside every retriever):

    rewriting fails            -> search the original question
    router fails               -> config.default_strategy (hybrid)
    sparse retrieval fails     -> dense retrieval (in the dispatcher)
    multi-query generation     -> the single (rewritten) query
    reranker fails             -> retrieval ranking, fallback_used=True
    compression fails          -> reranked chunks within the budget
    no evidence                -> empty documents; generation abstains
    PostgreSQL / Qdrant down   -> DependencyUnavailable (503): never an
                                  unfiltered search

Telemetry: one structured log line per query (counts, strategy and
per-stage latency; never question or document text) and, when
LANGSMITH_TRACING=true, one LangSmith span per stage. Span inputs and
outputs are reduced to counts and lengths so query and document text
are not sent to LangSmith from these spans.
"""

import logging
import time

from langsmith import traceable

from app.observability.context import get_request_id
from app.observability.metrics import (
    COMPRESSION_DURATION,
    QUERY_REWRITE_DURATION,
    RERANK_DURATION,
    RETRIEVAL_DURATION,
)
from app.observability.timing import measure_time
from app.retrieval.evidence_guard import drop_foreign_documents
from app.retrieval.fallback import (
    HYBRID_ONLY,
    compress_with_fallback,
    rerank_with_fallback,
)
from app.retrieval.orchestration_config import RetrievalConfig
from app.retrieval.query_rewriter import rewrite_with_fallback
from app.retrieval.router_schema import QueryRoute, RetrievalStrategy
from app.retrieval.schemas import RetrievalResponse, RetrievedDocument

logger = logging.getLogger(__name__)

# Stage -> (operation name, Prometheus histogram, error stage label).
# Routing records its own histogram (rag_routing_duration_seconds).
_STAGE_METRICS = {
    "rewrite": ("query_rewriting", QUERY_REWRITE_DURATION, None),
    "retrieval": ("retrieval", RETRIEVAL_DURATION, "retrieval"),
    "reranking": ("cross_encoder_reranking", RERANK_DURATION, "rerank"),
    "compression": ("contextual_compression", COMPRESSION_DURATION, None),
}

# Conversation history passed to the rewriter: the latest turns only.
MAX_HISTORY_TURNS = 6
MAX_HISTORY_CHARS = 4000


def format_history(history) -> str:
    """Recent turns as "role: text" lines, newest last, bounded."""

    if not history:
        return ""

    lines = []
    for turn in list(history)[-MAX_HISTORY_TURNS:]:
        if isinstance(turn, dict):
            role, text = turn.get("role", "user"), turn.get("content", "")
        else:
            role, text = "user", str(turn)
        text = " ".join(str(text).split())
        if text:
            lines.append(f"{role}: {text}")

    return "\n".join(lines)[-MAX_HISTORY_CHARS:]


def bound_context(documents: list[dict], max_chars: int) -> list[dict]:
    """Documents in rank order while their content fits the budget."""

    kept, used = [], 0
    for document in documents:
        size = len(document.get("content") or "")
        if used + size > max_chars:
            continue
        kept.append(document)
        used += size
    return kept


# LangSmith spans: counts and lengths only, never text.

def _summarize(value):
    if isinstance(value, str):
        return {"chars": len(value)}
    if isinstance(value, (list, tuple)):
        return {"items": len(value)}
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return type(value).__name__


def _redact_inputs(inputs: dict) -> dict:
    return {
        key: _summarize(value)
        for key, value in inputs.items()
        if key not in ("self", "tenant_id")
    }


def _redact_outputs(outputs) -> dict:
    output = outputs.get("output", outputs) if isinstance(outputs, dict) else outputs
    return {"output": _summarize(output)}


def _span(name, run_type="chain"):
    return traceable(
        name=name,
        run_type=run_type,
        process_inputs=_redact_inputs,
        process_outputs=_redact_outputs,
    )


class AdvancedRetrievalOrchestrator:

    def __init__(
        self,
        config: RetrievalConfig,
        *,
        hybrid_retriever,
        query_rewriter=None,
        query_router=None,
        retrieval_dispatcher=None,
        reranker=None,
        compressor=None,
    ):
        # A stage runs only when it is enabled in `config` AND its
        # component is present; None disables it.
        self.config = config
        self.hybrid = hybrid_retriever
        self.query_rewriter = query_rewriter
        self.query_router = query_router
        self.retrieval_dispatcher = retrieval_dispatcher
        self.reranker = reranker
        self.compressor = compressor

    # Stages ---------------------------------------------------------------

    @_span("query_rewriting")
    def _rewrite(self, question, history_text):
        if not (self.config.enable_query_rewriting and self.query_rewriter):
            return question, False
        return rewrite_with_fallback(self.query_rewriter, question, context=history_text)

    @_span("routing")
    def _route(self, question):
        """(route or None, how it was chosen)."""

        if not (self.config.enable_routing and self.query_router and self.retrieval_dispatcher):
            return None, "disabled"

        route, method = self.query_router.route_with_method(question)

        if route.strategy == RetrievalStrategy.HYBRID and method == "fallback":
            route = route.model_copy(
                update={"strategy": RetrievalStrategy(self.config.default_strategy)}
            )
        if route.strategy == RetrievalStrategy.MULTI_QUERY and not self.config.enable_multi_query:
            route = route.model_copy(update={"strategy": RetrievalStrategy.HYBRID})
            method = f"{method}:multi_query_disabled"

        return route, method

    @_span("retrieval", run_type="retriever")
    def _retrieve(self, question, search_query, route, tenant_id):
        k = self.config.retrieval_k

        if route is None:
            strategy = RetrievalStrategy(self.config.default_strategy)
            if self.retrieval_dispatcher is None and strategy == RetrievalStrategy.HYBRID:
                return self.hybrid.retrieve(search_query, k=k, tenant_id=tenant_id), {
                    "strategy": strategy.value, "queries": [search_query],
                    "fallback": None, "document": None,
                }
            if self.retrieval_dispatcher is None:
                raise ValueError("A dispatcher is required for non-hybrid default strategies.")
            route = QueryRoute(strategy=strategy, reason="default strategy", complexity="n/a")

        out = self.retrieval_dispatcher.retrieve(
            question, route, tenant_id=tenant_id, k=k, search_query=search_query
        )
        return out["results"], out

    @_span("reranking")
    def _rerank(self, search_query, candidates):
        if not (self.config.enable_reranking and self.reranker) or not candidates:
            return {
                "documents": candidates[: self.config.rerank_k],
                "retrieval_method": HYBRID_ONLY,
                "fallback_used": False,
            }
        return rerank_with_fallback(self.reranker, search_query, candidates, k=self.config.rerank_k)

    @_span("compression")
    def _compress(self, search_query, documents):
        compressor = self.compressor if self.config.enable_compression else None
        if compressor is not None:
            compressor.max_total_chars = self.config.max_context_chars
        compressed_docs, compressed = compress_with_fallback(compressor, search_query, documents)
        # Always bounded, also when compression is off or failed.
        return bound_context(compressed_docs, self.config.max_context_chars), compressed

    # Pipeline -------------------------------------------------------------

    @_span("advanced_retrieval")
    def retrieve(self, question: str, tenant_id: str, *, history=None) -> RetrievalResponse:
        """Retrieve evidence for `question` in `tenant_id` only.

        tenant_id must come from the authenticated user. `history` is
        the recent conversation (strings or {"role", "content"} dicts),
        used only to rewrite the question into a standalone query.
        """

        timings = {}

        def timed(stage, func, *args):
            started = time.perf_counter()
            metric = _STAGE_METRICS.get(stage)
            try:
                if metric is None:
                    return func(*args)
                with measure_time(*metric):
                    return func(*args)
            finally:
                timings[f"{stage}_ms"] = round((time.perf_counter() - started) * 1000, 1)

        search_query, rewritten = timed(
            "rewrite", self._rewrite, question, format_history(history)
        )
        route, routing_method = timed("routing", self._route, question)
        candidates, retrieval = timed(
            "retrieval", self._retrieve, question, search_query, route, tenant_id
        )

        # Defence in depth: nothing outside the caller's tenant goes on.
        candidates = drop_foreign_documents(candidates, tenant_id)

        ranking = timed("reranking", self._rerank, search_query, candidates)
        documents, compressed = timed(
            "compression", self._compress, search_query, ranking["documents"]
        )

        retrieval_method = ranking["retrieval_method"] + (" + compression" if compressed else "")
        results = [RetrievedDocument.from_hit(hit, retrieval_method) for hit in documents]

        metadata = {
            "routing_method": routing_method,
            "routed": route is not None,
            "routing_reason": getattr(route, "reason", None),
            "retrieval_fallback": retrieval.get("fallback"),
            "document_filter": retrieval.get("document"),
            "queries_searched": len(retrieval.get("queries") or []),
            "query_rewritten": rewritten,
            "retrieval_method": retrieval_method,
            "rerank_fallback_used": ranking["fallback_used"],
            "compressed": compressed,
            "reranked_count": len(ranking["documents"]),
            "context_characters": sum(len(d.content) for d in results),
            # Model calls spent on retrieval (generation adds one more).
            "llm_calls": sum((
                bool(self.config.enable_query_rewriting and self.query_rewriter),
                routing_method.startswith("llm"),
                retrieval.get("strategy") == RetrievalStrategy.MULTI_QUERY.value,
            )),
            **timings,
        }

        response = RetrievalResponse(
            query=question,
            rewritten_query=search_query if rewritten else None,
            strategy=retrieval["strategy"],
            documents=results,
            candidates_retrieved=len(candidates),
            final_context_count=len(results),
            retrieval_metadata=metadata,
        )

        # One line per query: no question, query or document text.
        logger.info(
            "retrieval_completed",
            extra={
                "request_id": get_request_id(),
                "fields": {
                    "tenant_id": str(tenant_id),
                    "question_chars": len(question),
                    "selected_strategy": response.strategy,
                    "candidates_retrieved": response.candidates_retrieved,
                    "compressed_count": len(results),
                    **metadata,
                },
            },
        )

        return response
