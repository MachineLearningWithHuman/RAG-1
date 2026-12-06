"""One place for every retrieval-orchestration knob.

Production values come from settings (.env) through from_settings();
evaluation builds variants with dataclasses.replace() to switch one
component off at a time (see app/evaluation/evaluate_orchestration.py).
"""

from dataclasses import dataclass

from app.core.config import settings

# Strategies a router failure or a disabled router may fall back to.
DEFAULT_STRATEGIES = ("dense", "sparse", "hybrid")


@dataclass(frozen=True)
class RetrievalConfig:
    # Query transformation
    enable_query_rewriting: bool = True

    # Routing: when off (or the router fails), default_strategy is used.
    enable_routing: bool = True
    default_strategy: str = "hybrid"

    # Retrieval
    enable_multi_query: bool = True
    multi_query_count: int = 3

    # Candidate limits
    retrieval_k: int = 10      # candidates retrieved (and reranked)
    multi_query_k: int = 10    # candidates per generated query
    enable_reranking: bool = True
    rerank_k: int = 3          # chunks kept for generation

    # Compression and context budget (the budget also bounds the
    # uncompressed context when compression is off or fails)
    enable_compression: bool = True
    max_context_chars: int = 6000

    # Retrieval fusion
    rrf_constant: int = 60

    # Operational controls: concurrent sub-query searches (multi-query)
    max_parallel_queries: int = 4

    def __post_init__(self):
        for name in (
            "multi_query_count", "retrieval_k", "multi_query_k", "rerank_k",
            "max_context_chars", "rrf_constant", "max_parallel_queries",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1.")

        if self.default_strategy not in DEFAULT_STRATEGIES:
            raise ValueError(
                f"default_strategy must be one of {DEFAULT_STRATEGIES}."
            )

    @classmethod
    def from_settings(cls) -> "RetrievalConfig":
        return cls(
            enable_query_rewriting=settings.QUERY_REWRITE_ENABLED,
            enable_routing=settings.QUERY_ROUTING_ENABLED,
            enable_compression=settings.CONTEXT_COMPRESSION_ENABLED,
            max_context_chars=settings.COMPRESSION_MAX_TOTAL_CHARS,
        )
