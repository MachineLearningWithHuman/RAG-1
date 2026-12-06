"""Metadata-filtered retrieval: filename extraction, filter shape and
dispatcher behaviour (stubbed retrievers; PostgreSQL validation of the
filename is covered against real tenants in tests/security)."""

from unittest.mock import Mock

import pytest

from app.retrieval import retrieval_dispatcher
from app.retrieval.metadata_filter import (
    ResolvedDocument,
    build_document_filter,
    extract_document_reference,
)
from app.retrieval.retrieval_dispatcher import RetrievalDispatcher
from app.retrieval.router_schema import QueryRoute, RetrievalStrategy

TENANT = "00000000-0000-0000-0000-00000000000a"
DOC = ResolvedDocument(
    document_id="3a1b3507-0950-452b-a13b-338b1308972f", version=2, filename="rag_sample.txt"
)


@pytest.mark.parametrize(
    "question, filename",
    [
        ("Find the evaluation metrics in rag_sample.txt.", "rag_sample.txt"),
        ("What does 'Q3 report.pdf' say about stock?", "Q3 report.pdf"),
        ("Summarise reports/plan.DOCX", "plan.DOCX"),
        ("rows in ..\\..\\secrets.csv", "secrets.csv"),
        ("Explain LightGBM forecasting", None),
        ("What is a .txt file?", None),
        ("Look in archive.zip", None),  # unsupported extension
    ],
)
def test_extract_document_reference(question, filename):
    assert extract_document_reference(question) == filename


def test_document_filter_uses_validated_ids_and_payload_paths():
    conditions = {
        c.key: c.match.value for c in build_document_filter(TENANT, DOC).must
    }

    assert conditions == {
        "metadata.tenant_id": TENANT,
        "metadata.document_id": DOC.document_id,
        "metadata.document_version": 2,
    }


def route(strategy):
    return QueryRoute(strategy=strategy, reason="test", complexity="simple")


@pytest.fixture
def dispatcher():
    retrievers = {name: Mock(name=name) for name in ("dense", "sparse", "hybrid")}
    for retriever in retrievers.values():
        retriever.retrieve.return_value = [{"rank": 1, "score": 1.0, "content": "x", "metadata": {}}]
    multi = Mock()
    return RetrievalDispatcher(
        dense_retriever=retrievers["dense"],
        sparse_retriever=retrievers["sparse"],
        hybrid_retriever=retrievers["hybrid"],
        multi_query_retriever=multi,
    )


@pytest.mark.parametrize("strategy, attr", [
    (RetrievalStrategy.DENSE, "dense"),
    (RetrievalStrategy.SPARSE, "sparse"),
    (RetrievalStrategy.HYBRID, "hybrid"),
])
def test_each_strategy_keeps_the_tenant(dispatcher, strategy, attr):
    out = dispatcher.retrieve("q", route(strategy), tenant_id=TENANT, k=5, search_query="rewritten")

    getattr(dispatcher, attr).retrieve.assert_called_once_with("rewritten", k=5, tenant_id=TENANT)
    assert out["strategy"] == strategy.value


def test_metadata_route_filters_to_the_validated_document(dispatcher, monkeypatch):
    lookups = []
    monkeypatch.setattr(
        retrieval_dispatcher, "resolve_tenant_document",
        lambda tenant_id, filename: lookups.append((tenant_id, filename)) or DOC,
    )

    out = dispatcher.retrieve(
        "Find metrics in rag_sample.txt",
        route(RetrievalStrategy.METADATA_FILTERED),
        tenant_id=TENANT,
        search_query="evaluation metrics",
    )

    assert lookups == [(TENANT, "rag_sample.txt")]  # validated in this tenant
    kwargs = dispatcher.hybrid.retrieve.call_args.kwargs
    assert kwargs["tenant_id"] == TENANT
    ids = {c.key: c.match.value for c in kwargs["document_filter"].must}
    assert ids["metadata.document_id"] == DOC.document_id
    assert out["document"] == "rag_sample.txt"


def test_unknown_document_fails_closed(dispatcher, monkeypatch):
    monkeypatch.setattr(retrieval_dispatcher, "resolve_tenant_document", lambda *a: None)

    out = dispatcher.retrieve(
        "Find metrics in other_tenant.txt",
        route(RetrievalStrategy.METADATA_FILTERED),
        tenant_id=TENANT,
    )

    assert out["results"] == []
    dispatcher.hybrid.retrieve.assert_not_called()  # never searches other documents


def test_metadata_route_without_a_filename_uses_hybrid(dispatcher):
    out = dispatcher.retrieve(
        "Explain the forecasting report",
        route(RetrievalStrategy.METADATA_FILTERED),
        tenant_id=TENANT,
    )

    assert out["strategy"] == "hybrid"
    dispatcher.hybrid.retrieve.assert_called_once()


def test_multi_query_fuses_variants_in_the_tenant(dispatcher):
    dispatcher.multi_query.query_generator.generate.return_value = ["orig", "v1", "v2"]
    dispatcher.multi_query.retrieve.return_value = [
        {"query": "rewritten", "documents": [
            {"content": "a", "metadata": {"document_id": "d", "document_version": 1, "chunk_index": 0}},
        ]},
        {"query": "v1", "documents": [
            {"content": "b", "metadata": {"document_id": "d", "document_version": 1, "chunk_index": 1}},
            {"content": "a", "metadata": {"document_id": "d", "document_version": 1, "chunk_index": 0}},
        ]},
    ]

    out = dispatcher.retrieve(
        "orig", route(RetrievalStrategy.MULTI_QUERY), tenant_id=TENANT, k=5, search_query="rewritten"
    )

    kwargs = dispatcher.multi_query.retrieve.call_args.kwargs
    assert kwargs["tenant_id"] == TENANT
    assert kwargs["queries"] == ["rewritten", "v1", "v2"]
    assert [r["content"] for r in out["results"]] == ["a", "b"]  # found twice ranks first
    assert [r["rank"] for r in out["results"]] == [1, 2]


def test_multi_query_generation_failure_searches_single_query(dispatcher):
    dispatcher.multi_query.query_generator.generate.side_effect = RuntimeError("down")
    dispatcher.multi_query.retrieve.return_value = [{"query": "q", "documents": []}]

    dispatcher.retrieve("q", route(RetrievalStrategy.MULTI_QUERY), tenant_id=TENANT)

    assert dispatcher.multi_query.retrieve.call_args.kwargs["queries"] == ["q"]
