
# from sentence_transformers import CrossEncoder

# from app.hybrid_retrieval import HybridRetriever


# class RAGReranker:

#     def __init__(self):

#         print("Loading cross-encoder model...")

#         self.model = CrossEncoder(
#             "cross-encoder/ms-marco-MiniLM-L-6-v2",
#             device="cpu"
#         )

#         self.retriever = HybridRetriever()

#         print("Reranker initialized.")

#     def rerank(self, query, candidate_k=10, final_k=3):

#         # Stage 1: Candidate retrieval
#         candidates = self.retriever.retrieve(
#             query,
#             k=candidate_k
#         )

#         if not candidates:
#             return []

#         # Stage 2: Construct query-document pairs
#         pairs = [
#             [query, candidate["content"]]
#             for candidate in candidates
#         ]

#         # Stage 3: Cross-encoder scoring
#         scores = self.model.predict(
#             pairs,
#             show_progress_bar=False
#         )

#         # Stage 4: Attach relevance scores
#         for candidate, score in zip(candidates, scores):

#             candidate["rerank_score"] = float(score)

#         # Stage 5: Sort by relevance
#         ranked = sorted(
#             candidates,
#             key=lambda x: x["rerank_score"],
#             reverse=True
#         )

#         return ranked[:final_k]


# if __name__ == "__main__":

#     reranker = RAGReranker()

#     questions = [
#         "Which algorithm is used for demand forecasting?",
#         "How many SKUs and locations are supported?",
#         "What are the evaluation metrics?",
#         "What is the purpose of inventory optimization?",
#         "Which database handles customer authentication?"
#     ]

#     for query in questions:

#         print("\n" + "=" * 70)
#         print("QUESTION:", query)

#         results = reranker.rerank(
#             query,
#             candidate_k=10,
#             final_k=3
#         )

#         for result in results:

#             print("\nRerank score:", result["rerank_score"])
#             print("Source:", result["metadata"])
#             print("Content:", result["content"])








from sentence_transformers import CrossEncoder

from app.core.config import settings

# Tenant- and active-version-aware retriever (the old
# app/hybrid_retrieval.py searched every tenant's chunks).
from app.retrieval.hybrid_retrieval import HybridRetriever


class RAGReranker:

    def __init__(self):

        print("Loading cross-encoder model...")

        self.model = CrossEncoder(
            settings.RERANKER_MODEL,
            device="cpu"
        )

        self.retriever = HybridRetriever()

        print("Reranker initialized.")

    def rerank(
        self,
        query,
        candidates=None,
        final_k=3,
        *,
        candidate_k=10,
        tenant_id=None,
    ):
        """Rerank `candidates`, or retrieve them first when none are given.

        rerank(query, candidates, final_k=k) scores already-retrieved
        candidates (used by app/retrieval/fallback.py).
        rerank(query, candidate_k=10, final_k=3, tenant_id=...) retrieves
        tenant-scoped candidates first.
        """

        if isinstance(candidates, int):
            # The second positional argument used to be candidate_k.
            raise TypeError(
                "Pass candidate_k by keyword; the second argument is "
                "the candidate list."
            )

        if candidates is None:
            if tenant_id is None:
                raise ValueError("tenant_id is required to retrieve candidates.")

            # Stage 1: Hybrid candidate retrieval (tenant-scoped)
            candidates = self.retriever.retrieve(
                query,
                k=candidate_k,
                tenant_id=tenant_id,
            )

        return self.rerank_candidates(query, candidates, final_k)

    def rerank_candidates(self, query, candidates, final_k=3):
        """Score already-retrieved candidates with the cross-encoder.

        Separate from rerank() so callers can time retrieval and
        reranking independently.
        """

        if not candidates:
            return []

        candidate_count = len(candidates)

        # Stage 2: Query-document pairs
        pairs = [
            [query, candidate["content"]]
            for candidate in candidates
        ]

        # Stage 3: Cross-encoder inference
        scores = self.model.predict(
            pairs,
            show_progress_bar=False
        )

        # Stage 4: Attach ranking diagnostics
        for candidate, score in zip(candidates, scores):

            candidate["rerank_score"] = float(score)
            candidate["hybrid_score"] = candidate["score"]
            candidate["candidate_count"] = candidate_count

        # Stage 5: Sort by cross-encoder score
        ranked = sorted(
            candidates,
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        return ranked[:final_k]


if __name__ == "__main__":

    reranker = RAGReranker()

    query = "Which algorithm is used for demand forecasting?"

    results = reranker.rerank(
        query,
        candidate_k=10,
        final_k=3
    )

    for result in results:
        print("\nHybrid score:", result["hybrid_score"])
        print("Rerank score:", result["rerank_score"])
        print("Candidate count:", result["candidate_count"])
        print("Metadata:", result["metadata"])
        print("Content:", result["content"])
