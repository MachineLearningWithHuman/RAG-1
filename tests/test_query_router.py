from unittest.mock import Mock

import pytest

from app.retrieval.query_router import QueryRouter
from app.retrieval.router_schema import (
    QueryRoute,
    RetrievalStrategy,
)
from app.retrieval.rule_router import classify_simple_query


def test_router_selects_sparse_strategy():

    router = QueryRouter()

    router.chain = Mock()
    router.chain.invoke.return_value = QueryRoute(
        strategy=RetrievalStrategy.SPARSE,
        reason="Exact identifier search",
        complexity="simple",
    )

    result = router.route(
        "Find SKU-100045"
    )

    assert result.strategy == RetrievalStrategy.SPARSE


def test_router_falls_back_to_hybrid():

    router = QueryRouter()

    router.chain = Mock()
    router.chain.invoke.side_effect = RuntimeError(
        "Model unavailable"
    )

    result = router.route(
        "Explain inventory forecasting"
    )

    assert result.strategy == RetrievalStrategy.HYBRID


# Rules first, LLM only for ambiguous questions ---------------------------

@pytest.mark.parametrize(
    "question, expected",
    [
        ("Find SKU-100045", RetrievalStrategy.SPARSE),
        ("stock level for sku_77A", RetrievalStrategy.SPARSE),
        ("Find metrics in rag_sample.txt", RetrievalStrategy.METADATA_FILTERED),
        ("What does inside 'Q3 report.pdf' say?", RetrievalStrategy.METADATA_FILTERED),
        ("Summarise from reports/plan.docx", RetrievalStrategy.METADATA_FILTERED),
        # Not lookups: the word SKU(s) without an identifier.
        ("How many SKUs are supported?", None),
        ("What is the SKU count?", None),
        ("Explain LightGBM forecasting", None),
        # A filename without "in/from/inside/within" is ambiguous.
        ("Is rag_sample.txt up to date?", None),
    ],
)
def test_rule_classification(question, expected):
    assert classify_simple_query(question) == expected


def test_rules_skip_the_llm():
    router = QueryRouter()
    router.chain = Mock()

    route, method = router.route_with_method("Find metrics in rag_sample.txt")

    assert route.strategy == RetrievalStrategy.METADATA_FILTERED
    assert method == "rule"
    router.chain.invoke.assert_not_called()


def test_ambiguous_question_uses_the_llm():
    router = QueryRouter()
    router.chain = Mock()
    router.chain.invoke.return_value = QueryRoute(
        strategy=RetrievalStrategy.MULTI_QUERY,
        reason="Several subtopics",
        complexity="complex",
    )

    route, method = router.route_with_method(
        "Compare forecasting algorithms, metrics and inventory optimization"
    )

    assert route.strategy == RetrievalStrategy.MULTI_QUERY
    assert method == "llm"


def test_unparseable_llm_output_falls_back_to_hybrid():
    router = QueryRouter()
    router.chain = Mock()
    router.chain.invoke.return_value = None  # structured output failed to parse

    route, method = router.route_with_method("Explain inventory forecasting")

    assert route.strategy == RetrievalStrategy.HYBRID
    assert method == "fallback"
