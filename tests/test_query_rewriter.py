from unittest.mock import Mock

from app.retrieval.query_rewriter import QueryRewriter


def test_rewriter_returns_standalone_query():

    rewriter = QueryRewriter()

    rewriter.chain = Mock()
    rewriter.chain.invoke.return_value = Mock(
        content=(
            "Which machine learning algorithm is used "
            "for demand forecasting?"
        )
    )

    result = rewriter.rewrite(
        "What algorithm does it use?"
    )

    assert "algorithm" in result.lower()
    assert "demand forecasting" in result.lower()


def test_rewriter_falls_back_on_empty_response():

    rewriter = QueryRewriter()

    rewriter.chain = Mock()
    rewriter.chain.invoke.return_value = Mock(
        content=""
    )

    original = "What algorithm does it use?"

    assert rewriter.rewrite(original) == original