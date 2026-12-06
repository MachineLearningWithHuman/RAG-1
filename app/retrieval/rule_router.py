"""Deterministic routing for clear-cut questions, before any LLM call.

Rules only fire on unambiguous signals; everything else returns None
and goes to the LLM router. On a local GPU the LLM router costs a
model call per query, so rules handle the cheap, common cases.
"""

import re

from app.retrieval.metadata_filter import extract_document_reference
from app.retrieval.router_schema import RetrievalStrategy

# An identifier with a digit: SKU-100045, SKU_77A, SKU100045.
# Not "SKUs" or "SKU count" (concept questions, not lookups).
_SKU = re.compile(r"\bSKU[-_]?\d[\w-]*\b", re.IGNORECASE)

# "in / inside / from / within <file>" names a document to search.
_SCOPED_TO_DOCUMENT = re.compile(
    r"\b(in|inside|from|within)\s+[\"'`]?[\w ./\\-]*\.(pdf|txt|docx|csv)\b",
    re.IGNORECASE,
)


def classify_simple_query(question: str) -> RetrievalStrategy | None:
    """A strategy for clear cases, or None when an LLM should decide."""

    if _SCOPED_TO_DOCUMENT.search(question) and extract_document_reference(question):
        return RetrievalStrategy.METADATA_FILTERED

    if _SKU.search(question):
        return RetrievalStrategy.SPARSE

    return None
