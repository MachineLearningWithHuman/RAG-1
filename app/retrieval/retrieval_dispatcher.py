"""Run the retrieval strategy a QueryRoute selected.

Every strategy goes through HybridRetriever, so every search keeps the
tenant filter and the active-version filter; tenant_id is a required
keyword and must come from the authenticated user.

Results use the HybridRetriever shape ({rank, score, content,
metadata}), so reranking and generation work unchanged.
"""

import logging

from langchain_qdrant import RetrievalMode

from app.core.exceptions import DependencyUnavailable

from app.retrieval.hybrid_retrieval import HybridRetriever
from app.retrieval.metadata_filter import (
    build_document_filter,
    extract_document_reference,
    resolve_tenant_document,
)
from app.retrieval.multi_query import MultiQueryGenerator
from app.retrieval.multi_query_retriever import MultiQueryRetriever
from app.retrieval.orchestration_config import RetrievalConfig
from app.retrieval.router_schema import RetrievalStrategy
from app.retrieval.rrf import reciprocal_rank_fusion

logger = logging.getLogger(__name__)

# A BM25 (sparse) search failing like this is a local model problem
# (FastEmbed load or inference), not a Qdrant outage, so the dense
# search is a permitted fallback. Outages (DependencyUnavailable)
# propagate: dense would fail the same way.
SPARSE_FAILURES = (RuntimeError, OSError, ImportError, MemoryError)


class RetrievalDispatcher:

    def __init__(
        self,
        dense_retriever,
        sparse_retriever,
        hybrid_retriever,
        multi_query_retriever,
        config: RetrievalConfig | None = None,
    ):
        self.dense = dense_retriever
        self.sparse = sparse_retriever
        self.hybrid = hybrid_retriever
        self.multi_query = multi_query_retriever
        self.config = config or RetrievalConfig()

    @classmethod
    def from_hybrid(
        cls,
        hybrid_retriever: HybridRetriever,
        config: RetrievalConfig | None = None,
    ) -> "RetrievalDispatcher":
        """Build every strategy on the shared Qdrant client."""

        config = config or RetrievalConfig()
        return cls(
            dense_retriever=HybridRetriever(RetrievalMode.DENSE),
            sparse_retriever=HybridRetriever(RetrievalMode.SPARSE),
            hybrid_retriever=hybrid_retriever,
            multi_query_retriever=MultiQueryRetriever(
                hybrid_retriever,
                MultiQueryGenerator(num_queries=config.multi_query_count),
                max_parallel_queries=config.max_parallel_queries,
            ),
            config=config,
        )

    def retrieve(
        self,
        question: str,
        route,
        *,
        tenant_id: str,
        k: int = 10,
        search_query: str | None = None,
    ) -> dict:
        """Retrieve with the routed strategy.

        question is the user's original question: it names the document
        for METADATA_FILTERED and seeds MULTI_QUERY generation.
        search_query (default: question) is what the other strategies
        search with, for example a rewritten query.
        """

        search_query = search_query or question
        strategy = route.strategy
        reason = route.reason
        document = None
        fallback = None
        queries = [search_query]

        if strategy == RetrievalStrategy.DENSE:
            results = self.dense.retrieve(search_query, k=k, tenant_id=tenant_id)

        elif strategy == RetrievalStrategy.SPARSE:
            try:
                results = self.sparse.retrieve(search_query, k=k, tenant_id=tenant_id)
            except DependencyUnavailable:
                raise
            except SPARSE_FAILURES as exc:
                logger.warning(
                    "Sparse retrieval failed (%s); using dense retrieval",
                    type(exc).__name__,
                )
                strategy, fallback = RetrievalStrategy.DENSE, "sparse_to_dense"
                results = self.dense.retrieve(search_query, k=k, tenant_id=tenant_id)

        elif strategy == RetrievalStrategy.MULTI_QUERY:
            results, queries = self._multi_query(question, search_query, k, tenant_id)

        elif strategy == RetrievalStrategy.METADATA_FILTERED:
            filename = extract_document_reference(question)

            if filename is None:
                # The LLM chose this route but no document is named.
                strategy = RetrievalStrategy.HYBRID
                reason = "No document named; using hybrid retrieval"
                results = self.hybrid.retrieve(search_query, k=k, tenant_id=tenant_id)
            else:
                resolved = resolve_tenant_document(tenant_id, filename)
                if resolved is None:
                    # Fail closed: the user asked about one document, so
                    # never answer from others. Unknown, unindexed and
                    # other tenants' files look the same.
                    reason = "Named document not found"
                    results = []
                else:
                    document = resolved.filename
                    results = self.hybrid.retrieve(
                        search_query,
                        k=k,
                        tenant_id=tenant_id,
                        document_filter=build_document_filter(tenant_id, resolved),
                    )

        elif strategy == RetrievalStrategy.HYBRID:
            results = self.hybrid.retrieve(search_query, k=k, tenant_id=tenant_id)

        else:
            raise ValueError(f"Unsupported retrieval strategy: {strategy}")

        return {
            "results": results,
            "strategy": strategy.value,
            "routing_reason": reason,
            "document": document,
            "fallback": fallback,
            # Queries actually searched (several for multi-query).
            "queries": queries,
        }

    def _multi_query(self, question, search_query, k, tenant_id) -> tuple[list[dict], list[str]]:

        try:
            queries = self.multi_query.query_generator.generate(question)
        except Exception as exc:  # noqa: BLE001 - variants are optional
            logger.warning(
                "Multi-query generation failed; searching the single query",
                extra={"error_type": type(exc).__name__},
            )
            queries = [search_query]

        # Search the (possibly rewritten) query instead of the raw one.
        queries = list(dict.fromkeys([search_query, *queries[1:]]))

        result_sets = self.multi_query.retrieve(
            question,
            k=self.config.multi_query_k,
            tenant_id=tenant_id,
            queries=queries,
        )
        fused = reciprocal_rank_fusion(
            result_sets, k=self.config.rrf_constant, top_n=k
        )

        # "rank" becomes the fused rank. "score" stays the Qdrant score
        # of the hit; the RRF score lives in "rrf_score" (different
        # scales, never mixed).
        return [
            {**item, "rank": rank}
            for rank, item in enumerate(fused, start=1)
        ], queries
