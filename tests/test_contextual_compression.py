"""Contextual compression: extraction and metadata preservation with a
fake scorer. This does not measure the real cross-encoder's relevance
quality."""

from unittest.mock import Mock

import pytest

from app.generation import RAGGeneration
from app.reranking import RAGReranker
from app.retrieval.contextual_compression import (
    ContextualCompressor
)
from app.retrieval.fallback import compress_with_fallback


class FakeCrossEncoder:
    """Scores a (query, sentence) pair by shared lowercase words."""

    def __init__(self):
        self.calls = 0

    def predict(self, pairs, batch_size=None):
        self.calls += 1
        return [
            len(set(query.lower().split()) & set(sentence.lower().split()))
            for query, sentence in pairs
        ]


def test_compressor_preserves_source_metadata():

    compressor = ContextualCompressor(
        max_sentences_per_doc=2
    )

    # Avoid loading the actual model in this unit test.
    compressor.model = FakeCrossEncoder()

    docs = [
        {
            "id": "chunk-001",
            "content": (
                "LightGBM is a gradient boosting framework. "
                "It handles missing values during split finding. "
                "It supports categorical features."
            ),
            "metadata": {
                "source": "ml_guide.pdf",
                "document_version": 2,
                "chunk_index": 4,
            },
        }
    ]

    result = compressor.compress(
        "How does LightGBM handle missing values?",
        docs
    )

    assert len(result) == 1

    # Original chunk identity is unchanged.
    assert result[0]["id"] == "chunk-001"
    assert result[0]["metadata"] == docs[0]["metadata"]

    # Whole sentences only, in document order (the default window of 1
    # keeps the neighbours of the two selected sentences).
    assert result[0]["content"] == docs[0]["content"]
    assert result[0]["compression"]["strategy"] == "sentences"

    # The input is not modified.
    assert docs[0]["content"].endswith("It supports categorical features.")


def test_constructor_does_not_load_a_model_until_used():
    compressor = ContextualCompressor()
    assert compressor._model is None


def test_total_character_budget_is_respected():
    compressor = ContextualCompressor(max_sentences_per_doc=5, max_total_chars=60)
    compressor.model = FakeCrossEncoder()
    docs = [
        {"content": "Demand forecasting uses LightGBM models daily.", "metadata": {"chunk_index": i}}
        for i in range(3)
    ]

    result = compressor.compress("forecasting", docs)

    assert sum(len(d["content"]) for d in result) <= 60
    assert [d["metadata"]["chunk_index"] for d in result] == [0]


# Fallback ---------------------------------------------------------------

DOCS = [{"content": "Short.", "metadata": {"source": "a.txt"}}]


def test_compressor_failure_keeps_full_chunks():
    compressor = Mock()
    compressor.compress.side_effect = RuntimeError("CUDA error")

    assert compress_with_fallback(compressor, "q", DOCS) == (DOCS, False)


def test_empty_compression_keeps_full_chunks():
    compressor = ContextualCompressor()
    compressor.model = FakeCrossEncoder()  # "Short." is under min_sentence_chars

    assert compress_with_fallback(compressor, "q", DOCS) == (DOCS, False)


def test_programming_errors_are_not_hidden():
    compressor = Mock()
    compressor.compress.side_effect = TypeError("bug")

    with pytest.raises(TypeError):
        compress_with_fallback(compressor, "q", DOCS)


# Pipeline ---------------------------------------------------------------

CHUNK = {
    "rank": 1,
    "score": 0.9,
    "content": (
        "The system processes approximately 100,000 SKUs. "
        "The evaluation metrics include MAE, RMSE and WAPE. "
        "Snowflake is used as the central data warehouse."
    ),
    "metadata": {
        "source": "rag_sample.txt",
        "start_index": 409,
        "document_id": "3a1b3507-0950-452b-a13b-338b1308972f",
        "document_version": 1,
        "chunk_index": 1,
        "_id": "5f0c6a77-0000-4000-8000-000000000001",
        "tenant_id": "00000000-0000-0000-0000-00000000000a",
    },
}


def test_ask_cites_the_original_chunk_of_compressed_context():
    reranker = RAGReranker.__new__(RAGReranker)
    reranker.model = Mock()
    reranker.model.predict.return_value = [0.8]
    reranker.retriever = Mock()
    reranker.retriever.retrieve.return_value = [CHUNK]

    rag = RAGGeneration.__new__(RAGGeneration)
    rag.reranker = reranker
    rag.compressor = ContextualCompressor(max_sentences_per_doc=1, window=0)
    rag.compressor.model = FakeCrossEncoder()
    rag.chain = Mock()
    rag.chain.invoke.return_value = "MAE, RMSE and WAPE [S1]."

    result = rag.ask("What are the evaluation metrics?", k=1, tenant_id="00000000-0000-0000-0000-00000000000a")

    # The LLM saw only the relevant sentence...
    context = rag.chain.invoke.call_args.args[0]["context"]
    assert "The evaluation metrics include MAE, RMSE and WAPE." in context
    assert "Snowflake" not in context
    assert result["retrieved_contexts"] == ["The evaluation metrics include MAE, RMSE and WAPE."]

    # ...but [S1] still identifies the original chunk.
    source = result["sources"][0]
    assert source["source_id"] == "S1"
    assert source["source"] == "rag_sample.txt"
    assert source["document_id"] == CHUNK["metadata"]["document_id"]
    assert source["document_version"] == 1
    assert source["chunk_index"] == 1
    assert source["chunk_id"] == CHUNK["metadata"]["_id"]
    assert source["start_index"] == 409
    assert source["compressed"] is True
    assert result["retrieval_method"].endswith("+ compression")
