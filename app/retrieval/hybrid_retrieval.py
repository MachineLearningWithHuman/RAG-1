from app.database.active_versions import (
    get_active_document_versions,
)

from qdrant_client.models import Filter

from app.retrieval.active_version_filter import (
    build_active_version_filter,
    build_tenant_filter,
)

from app.ingestion import get_hybrid_vector_store


class HybridRetriever:

    def __init__(self):
        self.vector_store = get_hybrid_vector_store()

    def retrieve(
        self,
        query: str,
        k: int = 10,
        *,
        tenant_id: str,
    ) -> list[dict]:
        """Search only the caller's tenant, and only active versions.

        tenant_id is required (no default) and must come from the
        authenticated user, never from the request body.
        """

        active_versions = get_active_document_versions(tenant_id)

        # Fail closed: never search all Qdrant records when
        # PostgreSQL has no active documents for this tenant.
        if not active_versions:
            return []

        # Both conditions must hold: the chunk belongs to this
        # tenant AND to one of the tenant's active versions.
        search_filter = Filter(
            must=[
                build_tenant_filter(tenant_id),
                build_active_version_filter(active_versions),
            ]
        )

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