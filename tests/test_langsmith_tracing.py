"""LangSmith configuration, content policy and the RAG request trace.

The trace test captures runs with a mock LangSmith client: nothing is
sent to LangSmith."""

import os
from unittest.mock import Mock

import langsmith
import pytest

from app.generation import PROMPT_VERSION, RAGGeneration
from app.observability import langsmith_config
from app.observability.langsmith_config import (
    rag_trace_metadata,
    tenant_reference,
    validate_langsmith_config,
)
from app.reranking import RAGReranker
from app.retrieval.orchestration_config import RetrievalConfig

TENANT = "3f1c2a9e-0000-4000-8000-00000000000a"
QUESTION = "What is the salary of employee 4711?"
DOCUMENT_TEXT = "Confidential: employee 4711 earns 99,000."


@pytest.fixture
def env(monkeypatch):
    for name in ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT",
                 "LANGSMITH_HIDE_CONTENT", "LANGSMITH_HIDE_INPUTS", "LANGSMITH_HIDE_OUTPUTS"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


# Configuration ------------------------------------------------------------

def test_tracing_without_api_key_is_rejected(env):
    env.setenv("LANGSMITH_TRACING", "true")

    with pytest.raises(RuntimeError, match="API key is missing"):
        validate_langsmith_config()


def test_disabled_tracing_needs_no_key_and_changes_nothing(env):
    assert validate_langsmith_config() == {
        "enabled": False, "project": "enterprise-rag-dev", "hide_content": True,
    }
    assert "LANGSMITH_HIDE_INPUTS" not in os.environ


def test_content_is_hidden_by_default_when_tracing(env):
    env.setenv("LANGSMITH_TRACING", "true")
    env.setenv("LANGSMITH_API_KEY", "test-key")
    env.setenv("LANGSMITH_PROJECT", "RAG1")

    config = validate_langsmith_config()

    assert config == {"enabled": True, "project": "RAG1", "hide_content": True}
    assert os.environ["LANGSMITH_HIDE_INPUTS"] == "true"
    assert os.environ["LANGSMITH_HIDE_OUTPUTS"] == "true"


def test_content_can_be_shown_explicitly(env):
    env.setenv("LANGSMITH_TRACING", "true")
    env.setenv("LANGSMITH_API_KEY", "test-key")
    env.setenv("LANGSMITH_HIDE_CONTENT", "false")

    validate_langsmith_config()

    assert "LANGSMITH_HIDE_INPUTS" not in os.environ


def test_explicit_hide_setting_wins(env):
    env.setenv("LANGSMITH_TRACING", "true")
    env.setenv("LANGSMITH_API_KEY", "test-key")
    env.setenv("LANGSMITH_HIDE_OUTPUTS", "false")

    validate_langsmith_config()

    assert os.environ["LANGSMITH_HIDE_INPUTS"] == "true"
    assert os.environ["LANGSMITH_HIDE_OUTPUTS"] == "false"


# Tenant reference and metadata --------------------------------------------

def test_tenant_reference_is_opaque_and_stable():
    ref = tenant_reference(TENANT)

    assert ref == tenant_reference(TENANT)
    assert ref != tenant_reference("3f1c2a9e-0000-4000-8000-00000000000b")
    assert TENANT not in ref and TENANT.split("-")[0] not in ref
    assert ref.startswith("tenant-") and len(ref) == len("tenant-") + 16


def test_tenant_reference_depends_on_the_secret(monkeypatch):
    first = tenant_reference(TENANT)
    monkeypatch.setenv("JWT_SECRET_KEY", "another-secret")

    assert tenant_reference(TENANT) != first  # not reversible by plain hashing


def test_metadata_has_no_secrets_or_raw_ids(monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "super-secret-signing-key")

    metadata = rag_trace_metadata(
        tenant_id=TENANT, llm_model="llama3.1:8b", prompt_version=PROMPT_VERSION,
        retrieval_config={"enable_reranking": True, "rerank_k": 3},
    )

    text = repr(metadata)
    assert "super-secret" not in text and TENANT not in text
    assert metadata["model"] == "llama3.1:8b"
    assert metadata["prompt_version"] == "rag_prompt_v1"
    assert metadata["app_version"] == langsmith_config.APP_VERSION
    assert metadata["retrieval_rerank_k"] == 3


# The request trace ---------------------------------------------------------

@pytest.fixture
def rag():
    reranker = RAGReranker.__new__(RAGReranker)
    reranker.model = Mock()
    reranker.model.predict.return_value = [0.9]
    reranker.retriever = Mock()
    reranker.retriever.retrieve.return_value = [{
        "rank": 1, "score": 0.8, "content": DOCUMENT_TEXT,
        "metadata": {"tenant_id": TENANT, "source": "hr.txt", "chunk_index": 0},
    }]

    service = RAGGeneration.__new__(RAGGeneration)
    service.reranker = reranker
    service.config = RetrievalConfig(
        enable_query_rewriting=False, enable_routing=False, enable_compression=False,
    )
    service.chain = Mock()
    service.chain.invoke.return_value = "99,000 [S1]."
    return service


def capture_runs(rag, question):
    client = Mock(spec=langsmith.Client)
    with langsmith.tracing_context(enabled=True, client=client, project_name="test"):
        result = rag.ask(question, k=1, tenant_id=TENANT)
    runs = {}
    for call in client.create_run.call_args_list + client.update_run.call_args_list:
        kwargs = call.kwargs
        runs.setdefault(kwargs.get("name") or kwargs.get("run_id"), []).append(kwargs)
    posted = [c.kwargs for c in client.create_run.call_args_list]
    return result, posted, repr(client.mock_calls)


def test_request_has_a_root_trace_with_metadata_and_stage_spans(rag):
    result, posted, _ = capture_runs(rag, QUESTION)

    assert result["answer"] == "99,000 [S1]."
    names = [run["name"] for run in posted]
    assert "enterprise_rag_query" in names
    for stage in ("advanced_retrieval", "retrieval", "reranking"):
        assert stage in names, names

    root = next(run for run in posted if run["name"] == "enterprise_rag_query")
    metadata = root["extra"]["metadata"]
    assert metadata["prompt_version"] == "rag_prompt_v1"
    assert metadata["tenant_ref"] == tenant_reference(TENANT)
    assert "rag" in root["tags"] and "cross-encoder" in root["tags"]
    assert root["inputs"] == {"question_chars": len(QUESTION), "top_k": 1}


def test_trace_never_contains_question_document_or_tenant_id(rag):
    _, _, everything_sent = capture_runs(rag, QUESTION)

    assert "4711" not in everything_sent        # question and document text
    assert "99,000" not in everything_sent      # answer
    assert TENANT not in everything_sent        # raw tenant ID


def test_generation_run_is_named(rag):
    rag.ask(QUESTION, k=1, tenant_id=TENANT)

    config = rag.chain.invoke.call_args.kwargs["config"]
    assert config["run_name"] == "llm_generation"
    assert PROMPT_VERSION in config["tags"]
