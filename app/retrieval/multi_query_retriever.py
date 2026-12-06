from langsmith.utils import ContextThreadPoolExecutor


class MultiQueryRetriever:
    """Search several queries, concurrently but bounded.

    The searches are blocking (Qdrant client, PostgreSQL), so they run
    in a small thread pool rather than on an event loop. At most
    `max_parallel_queries` run at once, to bound CPU, memory and load
    on Qdrant. ContextThreadPoolExecutor carries the request context
    (LangSmith trace) into the worker threads.
    """

    def __init__(
        self,
        hybrid_retriever,
        query_generator,
        max_parallel_queries: int = 4,
    ):
        self.hybrid_retriever = hybrid_retriever
        self.query_generator = query_generator
        self.max_parallel_queries = max_parallel_queries

    def retrieve(self, question, k=10, *, tenant_id: str, queries=None):
        """One result set per query, all in the caller's tenant, in the
        order of `queries`.

        tenant_id is required and must come from the authenticated
        user; every sub-query goes through the tenant- and
        active-version-filtered HybridRetriever. Pass `queries` to skip
        query generation. A failing sub-query fails the whole call.
        """

        if queries is None:
            queries = self.query_generator.generate(question)

        def search(query):
            return {
                "query": query,
                "documents": self.hybrid_retriever.retrieve(
                    query,
                    k=k,
                    tenant_id=tenant_id,
                ),
            }

        if len(queries) <= 1 or self.max_parallel_queries <= 1:
            return [search(query) for query in queries]

        workers = min(self.max_parallel_queries, len(queries))
        with ContextThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(search, queries))
