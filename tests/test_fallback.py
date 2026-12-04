from unittest.mock import Mock

from app.retrieval.fallback import retrieve_with_fallback


def test_reranker_failure_uses_hybrid_results():

    candidates = [
        {"content": "Inventory forecasting"},
        {"content": "Demand prediction"},
    ]

    retriever = Mock()
    retriever.retrieve.return_value = candidates

    reranker = Mock()
    reranker.rerank.side_effect = RuntimeError(
        "Reranker unavailable"
    )

    result = retrieve_with_fallback(
        retriever,
        reranker,
        "What is inventory forecasting?",
        k=1,
    )

    assert result["fallback_used"] is True
    assert result["retrieval_method"] == "hybrid_rrf"
    assert len(result["documents"]) == 1
