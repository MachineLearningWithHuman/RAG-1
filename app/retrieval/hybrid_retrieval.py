from app.database.active_versions import (
    get_active_document_versions,
)

from qdrant_client.models import Filter

from app.retrieval.active_version_filter import (
    build_active_version_filter,
    build_tenant_filter,
)

from app.core.dependency_status import dependency_registry
from app.core.exceptions import DependencyUnavailable
from app.ingestion import get_hybrid_vector_store
from langchain_qdrant import RetrievalMode
from app.retrieval.dependency_errors import classify_retrieval_outage

_OUTAGE_NAMES = {
    "postgres": "PostgreSQL",
    "qdrant": "Qdrant retrieval",
    "ollama": "Ollama embeddings",
}


class HybridRetriever:

    def __init__(self, retrieval_mode: RetrievalMode = RetrievalMode.HYBRID):
        # HYBRID (dense + BM25, fused), DENSE (semantic only) or
        # SPARSE (BM25 keywords only; no embedding call to Ollama).
        self.retrieval_mode = retrieval_mode
        self.vector_store = get_hybrid_vector_store(retrieval_mode)

    def retrieve(
        self,
        query: str,
        k: int = 10,
        *,
        tenant_id: str,
        document_filter: Filter | None = None,
    ) -> list[dict]:
        """Search only the caller's tenant, and only active versions.

        tenant_id is required (no default) and must come from the
        authenticated user, never from the request body.

        document_filter optionally narrows the search further (for
        example to one document). It is ANDed with the tenant and
        active-version filters, so it can never widen the search.

        Raises DependencyUnavailable when PostgreSQL, Ollama (query
        embedding) or Qdrant is down; other errors propagate as-is.
        """

        try:
            return self._retrieve(
                query, k, tenant_id=tenant_id, document_filter=document_filter
            )
        except DependencyUnavailable:
            raise
        except Exception as exc:
            dependency = classify_retrieval_outage(exc)
            if dependency is None:
                raise
            dependency_registry.update(dependency, False, type(exc).__name__)
            raise DependencyUnavailable(_OUTAGE_NAMES[dependency]) from exc

    def _retrieve(
        self,
        query: str,
        k: int,
        *,
        tenant_id: str,
        document_filter: Filter | None = None,
    ) -> list[dict]:

        active_versions = get_active_document_versions(tenant_id)

        # Fail closed: never search all Qdrant records when
        # PostgreSQL has no active documents for this tenant.
        if not active_versions:
            return []

        # Both conditions must hold: the chunk belongs to this
        # tenant AND to one of the tenant's active versions.
        conditions = [
            build_tenant_filter(tenant_id),
            build_active_version_filter(active_versions),
        ]
        if document_filter is not None:
            conditions.append(document_filter)

        search_filter = Filter(must=conditions)

        results = self.vector_store.similarity_search_with_score(
            query=query,
            k=k,
            filter=search_filter,
        )

        output = []

        for rank, (document, score) in enumerate(results, start=1):
            output.append({
                "rank": rank,
                "score": score,
                "content": document.page_content,
                "metadata": document.metadata,
            })

        return output