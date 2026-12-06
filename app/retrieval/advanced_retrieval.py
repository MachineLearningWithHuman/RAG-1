from app.retrieval.multi_query import MultiQueryGenerator
from app.retrieval.multi_query_retriever import MultiQueryRetriever
from app.retrieval.rrf import reciprocal_rank_fusion


class AdvancedRetriever:

    def __init__(self, hybrid_retriever, reranker):

        self.generator = MultiQueryGenerator(
            num_queries=3
        )

        self.multi_query_retriever = MultiQueryRetriever(
            hybrid_retriever,
            self.generator,
        )

        self.reranker = reranker

    def retrieve(self, question, final_k=3, *, tenant_id: str):

        result_sets = self.multi_query_retriever.retrieve(
            question,
            k=10,
            tenant_id=tenant_id,
        )

        fused_results = reciprocal_rank_fusion(
            result_sets,
            k=60,
            top_n=20,
        )

        # Adapt this call to your existing reranker interface.
        reranked = self.reranker.rerank(
            question,
            fused_results,
            final_k=final_k,
        )

        return {
            "results": reranked,
            "queries": [
                result["query"]
                for result in result_sets
            ],
            "retrieval_method": (
                "multi_query_hybrid_rrf_cross_encoder"
            ),
        }