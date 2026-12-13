"""Personal information is redacted from retrieved context, answers and
ingested text; ordinary business text is left alone."""

import dataclasses
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from prometheus_client import REGISTRY

from app import generation
from app.generation import RAGGeneration
from app.reranking import RAGReranker
from app.retrieval.evidence_guard import PII_REFUSAL, enforce_grounding
from app.retrieval.orchestration_config import RetrievalConfig
from app.security.pii import redact_and_record, redact_pii

TENANT = "3f1c2a9e-0000-4000-8000-0000000000aa"
PHONE = "+1 202-555-0143"
EMAIL = "mara.okafor@example.com"
CHUNK = f"Mara Okafor is the account manager. Phone: {PHONE}. Email: {EMAIL}."


# redact_pii ---------------------------------------------------------------

@pytest.mark.parametrize("text, entity", [
    ("Call (+91) 9876543210 today", "PHONE"),
    ("Call +91 98765 43210 today", "PHONE"),
    ("Call +1 (202) 555-0143 today", "PHONE"),
    ("Call 202.555.0143 today", "PHONE"),
    ("Write to jane.doe@example.com", "EMAIL"),
    ("See linkedin.com/in/jane-doe", "PROFILE_URL"),
    ("See https://github.com/janedoe", "PROFILE_URL"),
    ("DOB: 12/03/1990", "DOB"),
    ("Date of Birth - 4 March 1990", "DOB"),
    ("Address: 12 MG Road, Pune 411001", "ADDRESS"),
    ("Current CTC: 25 LPA", "SALARY"),
    ("an expected salary of $90,000 per annum", "SALARY"),
    ("PAN ABCDE1234F", "NATIONAL_ID"),
    ("Aadhaar 2345 6789 0123", "NATIONAL_ID"),
    ("SSN 123-45-6789", "NATIONAL_ID"),
    ("Card 4111 1111 1111 1111", "CARD"),
])
def test_personal_information_is_redacted(text, entity):
    redacted, counts = redact_pii(text)

    assert counts == {entity: 1}
    assert f"[REDACTED_{entity}]" in redacted


def test_only_the_value_of_a_labelled_field_is_redacted():
    redacted, _ = redact_pii("Address: 12 MG Road, Pune\nRole: Engineer")

    assert redacted == "Address: [REDACTED_ADDRESS]\nRole: Engineer"


@pytest.mark.parametrize("text", [
    "System Engineer | Infosys Dec 2016 - Apr 2018",
    "Service levels 10 20 30 40 50, MAE 12.5 13.7 14.2",
    "Minimum order quantity is 2,000 units; revenue 99,000 [S1].",
    "Orders from 2016-12-31 to 2018-01-01, z-score 2.05",
    "ISBN 978-0-306-40615-7",
    "We need to address the backlog before the review.",
    "Card-like 1234 5678 9012 3456 fails the Luhn check",
    "Mara Okafor is the account manager [S1].",
])
def test_business_text_is_unchanged(text):
    assert redact_pii(text) == (text, {})


def test_evaluation_corpus_and_dataset_have_no_false_positives():
    texts = [
        path.read_text(encoding="utf-8")
        for path in Path("data/evaluation/corpus").glob("*.txt")
        if path.name != "supplier_contacts.txt"   # deliberately contains PII
    ]
    for line in Path("data/evaluation/golden_dataset.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        texts += [record["question"], record["ground_truth"], *record["reference_contexts"]]

    assert [text for text in texts if redact_pii(text)[1]] == []


def test_redaction_is_counted_without_the_value():
    def sample():
        return REGISTRY.get_sample_value(
            "rag_pii_redactions_total", {"stage": "answer", "entity": "PHONE"}
        ) or 0.0

    before = sample()
    redacted, count = redact_and_record(f"Phone {PHONE}", stage="answer")

    assert count == 1 and PHONE not in redacted
    assert sample() == before + 1


# Evidence guard -----------------------------------------------------------

def test_pii_refusal_needs_no_citation_and_counts_as_abstention():
    answer, abstained = enforce_grounding(
        "Sorry, I cannot share personal information about Mara.", source_count=1
    )

    assert (answer, abstained) == (PII_REFUSAL, True)


# The query pipeline -------------------------------------------------------

@pytest.fixture
def rag():
    reranker = RAGReranker.__new__(RAGReranker)
    reranker.model = Mock()
    reranker.model.predict.return_value = [0.9]
    reranker.retriever = Mock()
    reranker.retriever.retrieve.return_value = [{
        "rank": 1, "score": 0.8, "content": CHUNK,
        "metadata": {"tenant_id": TENANT, "source": "contacts.txt", "chunk_index": 0},
    }]

    service = RAGGeneration.__new__(RAGGeneration)
    service.reranker = reranker
    service.config = RetrievalConfig(
        enable_query_rewriting=False, enable_routing=False, enable_compression=False,
    )
    service.chain = Mock()
    # A model that ignores the prompt and leaks a number anyway.
    service.chain.invoke.return_value = f"The phone number is {PHONE} [S1]."
    return service


def test_llm_never_sees_pii_and_answer_is_redacted(rag):
    result = rag.ask("What is Mara's phone number?", k=1, tenant_id=TENANT)

    context = rag.chain.invoke.call_args.args[0]["context"]
    assert PHONE not in context and EMAIL not in context
    assert "[REDACTED_PHONE]" in context and "Mara Okafor" in context

    assert result["answer"] == "The phone number is [REDACTED_PHONE] [S1]."
    assert result["pii_redacted"] is True
    assert result["pii_redactions"] == {"context": 2, "answer": 1}
    assert all(PHONE not in text for text in result["retrieved_contexts"])


def test_redaction_can_be_switched_off(rag, monkeypatch):
    monkeypatch.setattr(
        generation, "settings",
        dataclasses.replace(generation.settings, PII_REDACTION_ENABLED=False),
    )

    result = rag.ask("What is Mara's phone number?", k=1, tenant_id=TENANT)

    assert PHONE in result["answer"]
    assert result["pii_redacted"] is False


def test_refusal_from_the_model_is_kept(rag):
    rag.chain.invoke.return_value = "I cannot share personal information."

    result = rag.ask("What is Mara's phone number?", k=1, tenant_id=TENANT)

    assert result["answer"] == PII_REFUSAL
    assert result["abstained"] is True


# Ingestion ----------------------------------------------------------------

@pytest.fixture
def ingestion():
    try:
        from app import ingestion as module
    except Exception as exc:  # BM25 model or Ollama client unavailable
        pytest.skip(f"app.ingestion could not be imported: {exc}")
    return module


def _split(module):
    return module.split_documents(
        [Document(page_content=CHUNK, metadata={})],
        source="contacts.txt", document_hash="h", document_id="d",
        file_type="txt", tenant_id=TENANT, owner_user_id="u",
    )


def test_ingestion_redacts_before_chunks_are_stored(ingestion):
    chunks = _split(ingestion)

    text = " ".join(chunk.page_content for chunk in chunks)
    assert PHONE not in text and EMAIL not in text
    assert "[REDACTED_EMAIL]" in text and "Mara Okafor" in text


def test_ingestion_redaction_can_be_switched_off(ingestion, monkeypatch):
    monkeypatch.setattr(
        ingestion, "settings",
        dataclasses.replace(ingestion.settings, PII_REDACT_AT_INGESTION=False),
    )

    chunks = _split(ingestion)

    assert PHONE in " ".join(chunk.page_content for chunk in chunks)
