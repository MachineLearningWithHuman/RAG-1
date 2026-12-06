"""Query rewriting in RAGGeneration.ask: the rewritten query drives
retrieval and reranking; the ORIGINAL question drives generation."""

from unittest.mock import Mock

import httpx
import pytest
from prometheus_client import REGISTRY

from app.generation import RAGGeneration
from app.reranking import RAGReranker
from app.retrieval.query_rewriter import rewrite_with_fallback

TENANT = "00000000-0000-0000-0000-00000000000a"
ORIGINAL = "What algorithm does it use?"
REWRITTEN = "Which machine learning algorithm is used for demand forecasting?"

CANDIDATES = [
    {"rank": 1, "score": 0.9, "content": "Gradient boosting forecasts demand.",
     "metadata": {"source": "a.txt", "start_index": 0, "tenant_id": TENANT}},
]


def fallbacks(reason):
    return REGISTRY.get_sample_value(
        "rag_query_rewrite_fallbacks_total", {"reason": reason}
    ) or 0.0


def make_rewriter(output=None, error=None):
    rewriter = Mock()
    if error is not None:
        rewriter.rewrite.side_effect = error
    else:
        rewriter.rewrite.return_value = output
    return rewriter


@pytest.fixture
def rag():
    """Real ask() with stubbed retriever, cross-encoder and LLM chain."""

    reranker = RAGReranker.__new__(RAGReranker)
    reranker.model = Mock()
    reranker.model.predict.return_value = [0.8]
    reranker.retriever = Mock()
    reranker.retriever.retrieve.return_value = CANDIDATES

    service = RAGGeneration.__new__(RAGGeneration)
    service.reranker = reranker
    service.chain = Mock()
    service.chain.invoke.return_value = "Gradient boosting [S1]."
    return service


def test_rewritten_query_for_retrieval_original_for_generation(rag):
    rag.query_rewriter = make_rewriter(REWRITTEN)

    result = rag.ask(ORIGINAL, k=1, tenant_id=TENANT)

    rag.query_rewriter.rewrite.assert_called_once_with(question=ORIGINAL, context="")

    retrieve_args = rag.reranker.retriever.retrieve.call_args
    assert retrieve_args.args[0] == REWRITTEN
    assert retrieve_args.kwargs["tenant_id"] == TENANT  # isolation unchanged

    rerank_pairs = rag.reranker.model.predict.call_args.args[0]
    assert all(query == REWRITTEN for query, _ in rerank_pairs)

    prompt = rag.chain.invoke.call_args.args[0]
    assert prompt["question"] == ORIGINAL

    assert result["question"] == ORIGINAL
    assert result["search_query"] == REWRITTEN
    assert result["query_rewritten"] is True
    assert result["answer"] == "Gradient boosting [S1]."
    assert result["sources"][0]["source_id"] == "S1"  # citations unchanged


@pytest.mark.parametrize(
    "error",
    [httpx.ConnectError("connection refused"), httpx.ReadTimeout("slow"), RuntimeError("bad")],
)
def test_rewriter_failure_searches_with_original_question(rag, error):
    rag.query_rewriter = make_rewriter(error=error)
    before = fallbacks("error")

    result = rag.ask(ORIGINAL, k=1, tenant_id=TENANT)

    assert rag.reranker.retriever.retrieve.call_args.args[0] == ORIGINAL
    assert result["query_rewritten"] is False
    assert result["answer"] == "Gradient boosting [S1]."
    assert fallbacks("error") == before + 1


def test_disabled_rewriter_searches_with_original_question(rag):
    # RAGGeneration.query_rewriter defaults to None (QUERY_REWRITE_ENABLED=false)
    result = rag.ask(ORIGINAL, k=1, tenant_id=TENANT)

    assert rag.reranker.retriever.retrieve.call_args.args[0] == ORIGINAL
    assert result["search_query"] == ORIGINAL
    assert result["query_rewritten"] is False


@pytest.mark.parametrize(
    "output, expected",
    [
        (f"Rewritten search query: {REWRITTEN}", REWRITTEN),
        (f'"{REWRITTEN}"', REWRITTEN),
        (f"Here is the rewritten query:\n\n{REWRITTEN}", REWRITTEN),
        (f"{REWRITTEN}\n\nThis query clarifies the subject.", REWRITTEN),
    ],
)
def test_model_formatting_is_cleaned(output, expected):
    assert rewrite_with_fallback(make_rewriter(output), ORIGINAL) == (expected, True)


@pytest.mark.parametrize(
    "output, reason",
    [
        ("", "empty"),
        ("   \n  ", "empty"),
        ("x" * 301, "invalid"),
        ("algorithm used by [specific system or software]", "invalid"),
        ("pricing of <product name>", "invalid"),
    ],
)
def test_unusable_output_falls_back(output, reason):
    before = fallbacks(reason)

    assert rewrite_with_fallback(make_rewriter(output), ORIGINAL) == (ORIGINAL, False)
    assert fallbacks(reason) == before + 1


def test_unchanged_query_is_not_reported_as_rewritten():
    assert rewrite_with_fallback(make_rewriter(ORIGINAL), ORIGINAL) == (ORIGINAL, False)


def test_query_text_is_never_logged(caplog):
    secret_question = "What is the salary of employee 4711?"

    rewrite_with_fallback(make_rewriter(error=RuntimeError(secret_question)), secret_question)

    assert "4711" not in caplog.text
