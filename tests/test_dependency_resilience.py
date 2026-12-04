"""Failure classification for the reranker fallback, LLM generation and /ready."""

from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient
from ollama import ResponseError

from app.core.dependency_status import DependencyRegistry
from app.core.exceptions import DependencyUnavailable
from app.generation_service import generate_grounded_answer, is_ollama_outage
from app.retrieval.fallback import retrieve_with_fallback

CANDIDATES = [{"content": "first"}, {"content": "second"}, {"content": "third"}]


def _retriever(candidates=CANDIDATES):
    retriever = Mock()
    retriever.retrieve.return_value = list(candidates)
    return retriever


# Reranker fallback ------------------------------------------------------

def test_reranker_success_is_not_a_fallback():
    reranker = Mock()
    reranker.rerank.return_value = [{"content": "second"}]

    result = retrieve_with_fallback(_retriever(), reranker, "q", k=1, tenant_id="t-1")

    assert result == {
        "documents": [{"content": "second"}],
        "retrieval_method": "hybrid_rrf + cross_encoder",
        "fallback_used": False,
    }


def test_tenant_id_is_forwarded_to_the_retriever():
    retriever = _retriever()
    reranker = Mock()
    reranker.rerank.return_value = []

    retrieve_with_fallback(retriever, reranker, "q", k=2, tenant_id="tenant-a")

    retriever.retrieve.assert_called_once_with("q", k=10, tenant_id="tenant-a")


@pytest.mark.parametrize("error", [MemoryError(), OSError("model file"), ImportError("torch")])
def test_reranker_outages_fall_back_in_hybrid_order(error):
    reranker = Mock()
    reranker.rerank.side_effect = error

    result = retrieve_with_fallback(_retriever(), reranker, "q", k=2)

    assert result["fallback_used"] is True
    assert [d["content"] for d in result["documents"]] == ["first", "second"]


@pytest.mark.parametrize(
    "error",
    [ValueError("bad input"), TypeError("bug"), KeyError("content"),
     AttributeError("bug"), NotImplementedError(), RecursionError()],
)
def test_input_and_programming_errors_are_not_reranker_outages(error):
    reranker = Mock()
    reranker.rerank.side_effect = error

    with pytest.raises(type(error)):
        retrieve_with_fallback(_retriever(), reranker, "q", k=1)


def test_retrieval_failure_propagates_and_skips_reranking():
    retriever = Mock()
    retriever.retrieve.side_effect = RuntimeError("Qdrant down")
    reranker = Mock()

    with pytest.raises(RuntimeError, match="Qdrant down"):
        retrieve_with_fallback(retriever, reranker, "q", k=1)

    reranker.rerank.assert_not_called()


def test_no_candidates_skips_the_reranker():
    reranker = Mock()

    result = retrieve_with_fallback(_retriever([]), reranker, "q", k=3)

    assert result["documents"] == [] and result["fallback_used"] is False
    reranker.rerank.assert_not_called()


# Generation -------------------------------------------------------------

@pytest.mark.parametrize(
    "error",
    [
        ConnectionError("refused"),
        httpx.ConnectError("refused"),
        httpx.ReadTimeout("slow"),
        httpx.RemoteProtocolError("dropped"),
        ResponseError("runner crashed", 500),
        ResponseError("busy", 503),
        ResponseError("overloaded", 429),
    ],
)
def test_ollama_outages_become_dependency_unavailable(error):
    llm = Mock()
    llm.invoke.side_effect = error

    with pytest.raises(DependencyUnavailable) as raised:
        generate_grounded_answer(llm, {"question": "q"})

    assert raised.value.code == "DEPENDENCY_UNAVAILABLE"
    assert raised.value.__cause__ is error


@pytest.mark.parametrize(
    "error",
    [
        ResponseError("model not found", 404),
        ResponseError("invalid request", 400),
        ValueError("bad prompt"),
        KeyError("context"),
        TypeError("bug"),
    ],
)
def test_other_llm_errors_are_not_outages(error):
    llm = Mock()
    llm.invoke.side_effect = error

    assert not is_ollama_outage(error)
    with pytest.raises(type(error)):
        generate_grounded_answer(llm, {"question": "q"})


def test_generation_returns_the_answer():
    llm = Mock()
    llm.invoke.return_value = "grounded answer"

    assert generate_grounded_answer(llm, {"question": "q"}) == "grounded answer"


# Registry ---------------------------------------------------------------

def test_registry_starts_unknown_not_available():
    registry = DependencyRegistry()

    snapshot = registry.snapshot()
    assert all(not s["available"] and s["last_checked"] is None for s in snapshot.values())

    registry.update("postgres", True)
    assert registry.is_available("postgres")
    assert registry.snapshot()["postgres"]["last_checked"] is not None


# /ready -----------------------------------------------------------------

@pytest.fixture
def ready_client(monkeypatch):
    from app.api import main
    from app.core import dependency_checks, dependency_status

    registry = DependencyRegistry()
    monkeypatch.setattr(dependency_status, "dependency_registry", registry)
    monkeypatch.setattr(dependency_checks, "dependency_registry", registry)
    monkeypatch.setattr(main, "dependency_registry", registry)
    monkeypatch.setattr(main, "get_qdrant_client", lambda: object())

    def set_checks(postgres=True, qdrant=True, ollama=True):
        def make(ok):
            def check(*_):
                if not ok:
                    raise ConnectionError("down")
                return True
            return check

        monkeypatch.setattr(dependency_checks, "check_postgres", make(postgres))
        monkeypatch.setattr(dependency_checks, "check_qdrant", make(qdrant))
        monkeypatch.setattr(dependency_checks, "check_ollama", make(ollama))

    return TestClient(main.app), set_checks


def test_ready_when_all_checks_pass(ready_client):
    client, set_checks = ready_client
    set_checks()

    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"


def test_not_ready_names_only_the_failed_dependency(ready_client):
    client, set_checks = ready_client
    set_checks(ollama=False)

    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {
        "detail": {"status": "not_ready", "unavailable_dependencies": ["ollama"]}
    }
    assert "down" not in response.text  # no error text leaks
