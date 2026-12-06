"""The interface evaluation uses to ask the RAG application questions.

Evaluation depends on this Protocol only, not on FastAPI, Streamlit or
Qdrant. RAGGenerationAdapter implements it by calling the internal
RAGGeneration service directly (no HTTP round trip), so retrieval,
reranking, compression, generation and citation enforcement are the
same code the API runs.
"""

import time
from typing import Protocol


class RAGService(Protocol):

    def answer(self, question: str) -> dict:
        """
        Expected response:
        {
            "answer": "...",
            "abstained": False,
            "latency_ms": 1234.5,
            "sources": [
                {
                    "source_id": "S1",
                    "content": "...",
                    "metadata": {
                        "source": "document.pdf",
                        "document_id": "..."
                    }
                }
            ]
        }
        """
        ...


class RAGGenerationAdapter:
    """RAGService over app.generation.RAGGeneration for one tenant.

    Offline evaluation has no authenticated user, so the tenant is set
    explicitly (EVALUATION_TENANT_ID), never inferred.
    """

    def __init__(self, rag, tenant_id: str, top_k: int = 3):
        self.rag = rag
        self.tenant_id = tenant_id
        self.top_k = top_k

    def answer(self, question: str) -> dict:
        started = time.perf_counter()
        output = self.rag.ask(question, k=self.top_k, tenant_id=self.tenant_id)
        latency_ms = (time.perf_counter() - started) * 1000

        # ask() returns citation metadata in `sources` and the text the
        # LLM saw (after compression) in `retrieved_contexts`, in order.
        sources = [
            {
                "source_id": source["source_id"],
                "content": content,
                "metadata": {
                    key: source.get(key)
                    for key in (
                        "source", "document_id", "document_version",
                        "chunk_index", "chunk_id", "start_index",
                    )
                },
            }
            for source, content in zip(output["sources"], output["retrieved_contexts"])
        ]

        return {
            "answer": output["answer"],
            "abstained": output.get("abstained", False),
            "latency_ms": round(latency_ms, 1),
            "retrieval_method": output.get("retrieval_method"),
            "sources": sources,
        }
