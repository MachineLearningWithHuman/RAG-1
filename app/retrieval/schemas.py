"""The internal contract between retrieval orchestration and generation.

Retrievers, RRF, the reranker and the compressor exchange plain dicts
({rank, score, content, metadata, ...}); the orchestrator normalizes
its final result into these types.

Scores are kept apart because they mean different things and must not
be compared with each other:
- retrieval_score: the Qdrant score (hybrid search fuses dense and
  BM25 rankings, so this is itself a rank-fusion score);
- fusion_score: multi-query RRF, sum of 1 / (k + rank) over queries;
- rerank_score: the cross-encoder logit (unbounded, not a probability).
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetrievedDocument:
    # The original Qdrant point (chunk) ID, kept through compression.
    id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    retrieval_score: float | None = None
    fusion_score: float | None = None
    rerank_score: float | None = None
    # Position in the retrieval (or fused) ranking, before reranking.
    retrieval_rank: int | None = None
    retrieval_method: str | None = None
    # Set when contextual compression reduced `content`.
    compression: dict[str, Any] | None = None

    @classmethod
    def from_hit(cls, hit: dict, retrieval_method: str | None = None) -> "RetrievedDocument":
        metadata = dict(hit.get("metadata") or {})
        return cls(
            id=str(hit.get("id") or metadata.get("_id") or ""),
            content=hit.get("content") or hit.get("page_content") or "",
            metadata=metadata,
            retrieval_score=hit.get("hybrid_score", hit.get("score")),
            fusion_score=hit.get("rrf_score"),
            rerank_score=hit.get("rerank_score"),
            retrieval_rank=hit.get("rank"),
            retrieval_method=retrieval_method,
            compression=hit.get("compression"),
        )


@dataclass
class RetrievalResponse:
    query: str
    rewritten_query: str | None
    strategy: str
    documents: list[RetrievedDocument]
    candidates_retrieved: int = 0
    final_context_count: int = 0
    retrieval_metadata: dict[str, Any] = field(
        default_factory=dict
    )
