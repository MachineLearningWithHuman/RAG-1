"""Failure injection: each dependency down, one at a time.

| Failure            | Expected                                   |
|--------------------|--------------------------------------------|
| Ollama down        | controlled 503 DEPENDENCY_UNAVAILABLE      |
| Qdrant down        | retrieval fails safely (503, no leak)      |
| PostgreSQL down    | authenticated calls fail safely (503)      |
| Reranker disabled  | hybrid-ranking fallback answers the query  |

Failures are injected with REAL clients pointed at a port nothing
listens on (connection refused), not by stopping the shared services,
so the suite is safe to run next to a working stack.
"""

from unittest.mock import Mock

import pytest
from langchain_ollama import ChatOllama
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.api import main
from app.core.exceptions import DependencyUnavailable
from app.database.connection import engine
from app.generation import RAGGeneration
from app.generation_service import generate_grounded_answer
from app.reranking import RAGReranker
from app.retrieval import hybrid_retrieval
from app.retrieval.hybrid_retrieval import HybridRetriever
from app.security import dependencies
from tests.reliability.conftest import DEAD_URL

QUESTION = {"question": "Which algorithm is used for demand forecasting?", "top_k": 2}
LEAK_MARKERS = ("127.0.0.1", "Traceback", "Error(", "refused", "psycopg", "httpx")


def assert_controlled_503(response):
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "DEPENDENCY_UNAVAILABLE"
    for marker in LEAK_MARKERS:
        assert marker not in response.text


def dead_ollama():
    return ChatOllama(model="llama3.1:8b", base_url=DEAD_URL, client_kwargs={"timeout": 2})


def retriever_with_dead_qdrant(monkeypatch):
    """A HybridRetriever whose search goes to a dead Qdrant server."""

    dead_client = QdrantClient(url=DEAD_URL, timeout=2)
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.vector_store = Mock()
    retriever.vector_store.similarity_search_with_score.side_effect = (
        lambda **kwargs: dead_client.get_collections()
    )
    monkeypatch.setattr(
        hybrid_retrieval,
        "get_active_document_versions",
        lambda tenant_id: [{"document_id": "00000000-0000-0000-0000-000000000001", "version": 1}],
    )
    return retriever


class PipelineStub:
    """Stands in for RAGGeneration.ask and runs one real failing call."""

    def __init__(self, call):
        self.call = call

    def ask(self, question, k, *, tenant_id, history=None):
        return self.call()


# Ollama ------------------------------------------------------------------

def test_ollama_failure_is_handled():
    """The 10.6 example, adapted: our controlled exception is DependencyUnavailable."""

    llm = Mock()
    llm.invoke.side_effect = ConnectionError("Ollama unavailable")

    with pytest.raises(DependencyUnavailable) as raised:
        generate_grounded_answer(llm, "Test prompt")

    assert "Ollama" in str(raised.value)


def test_unreachable_ollama_server_is_a_dependency_outage():
    with pytest.raises(DependencyUnavailable, match="Ollama generation"):
        generate_grounded_answer(dead_ollama(), "Test prompt")


def test_query_returns_controlled_503_when_ollama_is_down(client, viewer_headers, monkeypatch):
    monkeypatch.setattr(
        main,
        "get_rag_service",
        lambda: PipelineStub(lambda: generate_grounded_answer(dead_ollama(), "prompt")),
    )

    assert_controlled_503(client.post("/query", json=QUESTION, headers=viewer_headers))


# Qdrant ------------------------------------------------------------------

def test_unreachable_qdrant_fails_retrieval_safely(monkeypatch):
    retriever = retriever_with_dead_qdrant(monkeypatch)

    with pytest.raises(DependencyUnavailable, match="Qdrant retrieval"):
        retriever.retrieve("query", k=5, tenant_id="00000000-0000-0000-0000-00000000000a")


def test_query_returns_controlled_503_when_qdrant_is_down(client, viewer_headers, monkeypatch):
    retriever = retriever_with_dead_qdrant(monkeypatch)
    monkeypatch.setattr(
        main,
        "get_rag_service",
        lambda: PipelineStub(lambda: retriever.retrieve("q", k=5, tenant_id="00000000-0000-0000-0000-00000000000a")),
    )

    assert_controlled_503(client.post("/query", json=QUESTION, headers=viewer_headers))


def test_qdrant_client_error_is_not_reported_as_an_outage(monkeypatch):
    """A 400 from Qdrant is a bad request (a bug), not an outage."""

    retriever = retriever_with_dead_qdrant(monkeypatch)
    bad_request = UnexpectedResponse(400, "Bad Request", b"{}", {})
    retriever.vector_store.similarity_search_with_score.side_effect = bad_request

    with pytest.raises(UnexpectedResponse):
        retriever.retrieve("query", k=5, tenant_id="00000000-0000-0000-0000-00000000000a")


# PostgreSQL ----------------------------------------------------------------

@pytest.fixture
def dead_database(monkeypatch):
    """Sessions for token validation go to a PostgreSQL that is not there."""

    dead_engine = create_engine(
        engine.url.set(host="127.0.0.1", port=1),
        connect_args={"connect_timeout": 2},
        pool_pre_ping=True,
    )
    monkeypatch.setattr(dependencies, "SessionLocal", sessionmaker(bind=dead_engine))
    yield
    dead_engine.dispose()


@pytest.mark.parametrize(
    "method, path",
    [("get", "/documents"), ("get", "/auth/me"), ("post", "/query")],
)
def test_authenticated_requests_fail_safely_without_postgres(
    client, viewer_headers, dead_database, method, path
):
    kwargs = {"json": QUESTION} if method == "post" else {}
    response = getattr(client, method)(path, headers=viewer_headers, **kwargs)

    assert_controlled_503(response)
    assert "raguser" not in response.text and "ragdb" not in response.text


def test_retrieval_reports_postgres_outage(monkeypatch):
    dead_engine = create_engine(
        engine.url.set(host="127.0.0.1", port=1), connect_args={"connect_timeout": 2}
    )

    def active_versions(tenant_id):
        with dead_engine.connect():
            pass

    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.vector_store = Mock()
    monkeypatch.setattr(hybrid_retrieval, "get_active_document_versions", active_versions)

    with pytest.raises(DependencyUnavailable, match="PostgreSQL"):
        retriever.retrieve("query", k=5, tenant_id="00000000-0000-0000-0000-00000000000a")
    retriever.vector_store.similarity_search_with_score.assert_not_called()
    dead_engine.dispose()


# Reranker ------------------------------------------------------------------

def test_disabled_reranker_falls_back_to_hybrid_ranking():
    """The real ask() pipeline, with a cross-encoder that cannot run."""

    candidates = [
        {"rank": 1, "score": 0.9, "content": "Gradient boosting forecasts demand.",
         "metadata": {"source": "a.txt", "start_index": 0, "tenant_id": "00000000-0000-0000-0000-00000000000a"}},
        {"rank": 2, "score": 0.5, "content": "Inventory is reviewed weekly.",
         "metadata": {"source": "b.txt", "start_index": 10, "tenant_id": "00000000-0000-0000-0000-00000000000a"}},
    ]

    reranker = RAGReranker.__new__(RAGReranker)
    reranker.model = Mock()
    reranker.model.predict.side_effect = RuntimeError("CUDA error: device unavailable")
    reranker.retriever = Mock()
    reranker.retriever.retrieve.return_value = candidates

    rag = RAGGeneration.__new__(RAGGeneration)
    rag.reranker = reranker
    rag.chain = Mock()
    rag.chain.invoke.return_value = "Gradient boosting [S1]."

    result = rag.ask("What forecasts demand?", k=1, tenant_id="00000000-0000-0000-0000-00000000000a")

    assert result["fallback_used"] is True
    assert result["retrieval_method"] == "hybrid_rrf"
    assert result["answer"] == "Gradient boosting [S1]."
    assert [s["source"] for s in result["sources"]] == ["a.txt"]  # hybrid order kept
