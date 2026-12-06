"""Contextual compression: keep the parts of each retrieved chunk that
are relevant to the query.

Input: reranked chunks, already filtered by tenant and active document
version (RAGGeneration.ask checks the tenant again before calling this).

    [{"content": "...", "metadata": {...}, "id": "original-chunk-id"}]

Each output document is a copy of its input chunk with only `content`
reduced and a `compression` summary added; id and metadata (source,
document_id, document_version, chunk_index, _id) are unchanged, so
citations point at the original chunk.

How content is reduced depends on what it is:
- prose: whole sentences are selected, never parts of one, so words
  such as "not", "except" or "only" inside a kept sentence survive.
  Each top-scoring sentence keeps a window of neighbours, a following
  sentence that qualifies it ("However, ...", "Except ...") and the
  sentence a dependent one refers back to ("This ...", "It ..."). Such
  a group is kept or dropped as a whole, never split by the budget.
- pipe tables: the header and separator are kept; rows are scored with
  the header for context and the best rows kept, in order.
- code, SQL and CSV rows: never cut; the chunk is kept whole.

All sentence and row pairs of one call are scored in a single batched
cross-encoder call.
"""

import re
from copy import deepcopy

import numpy as np
from sentence_transformers import CrossEncoder

PROSE = "prose"
TABLE = "table"
CODE = "code"

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

# A sentence starting like this qualifies the sentence before it.
_QUALIFIER_START = re.compile(
    r"^(however|but|except|excluding|unless|only|although|though|"
    r"note|not\b|no\b|never|this (does|is|will|should) not|"
    r"these (do|are) not|exceptions?|provided that|as long as|if\b)",
    re.IGNORECASE,
)

# A sentence starting like this depends on the sentence before it.
_DEPENDENT_START = re.compile(
    r"^(it|this|that|these|those|they|such|its|their|also|therefore|"
    r"thus|hence|as a result|in addition|otherwise|instead|then)\b",
    re.IGNORECASE,
)

_CODE_FENCE = re.compile(r"^\s*(```|~~~)", re.MULTILINE)
# Upper-case SQL keywords only, so prose like "select the items from"
# is not mistaken for a query.
_SQL = re.compile(
    r"\b(SELECT|INSERT|UPDATE|DELETE|CREATE|ALTER|WITH)\b[\s\S]*?"
    r"\b(FROM|INTO|SET|TABLE|AS|WHERE)\b"
)
_CODE_LINE = re.compile(
    r"^\s*(def |class |import |from \S+ import|return\b|if .*:$|for .*:$|"
    r"function\b|const |let |var |public |private |#include|@\w+)"
    r"|[{};]\s*$"
)
_PIPE_ROW = re.compile(r"^\s*\|?.*\|.*\|?\s*$")
_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_KEY_VALUE_LINE = re.compile(r"^[^\s:][^:]{0,60}:\s")


def content_kind(content: str, metadata: dict | None = None) -> str:
    """prose, table or code."""

    metadata = metadata or {}
    if str(metadata.get("file_type", "")).lower() == "csv":
        return TABLE

    lines = [line for line in content.splitlines() if line.strip()]

    if _CODE_FENCE.search(content) or _SQL.search(content):
        return CODE
    if sum(bool(_CODE_LINE.search(line)) for line in lines) >= 3:
        return CODE

    if sum(line.count("|") >= 2 for line in lines) >= 2:
        return TABLE
    if sum("\t" in line for line in lines) >= 2:
        return TABLE
    # "column: value" rows (how CSV rows are indexed)
    if len(lines) >= 2 and all(_KEY_VALUE_LINE.match(line) for line in lines):
        return TABLE

    return PROSE


class ContextualCompressor:

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        max_sentences_per_doc=4,
        min_sentence_chars=20,
        max_total_chars=6000,
        model=None,
        window=1,
        batch_size=64,
    ):
        # Pass an already-loaded CrossEncoder (e.g. the reranker's, which
        # is the same model) to avoid holding a second copy in memory.
        # Otherwise the model loads on first use, so a test can assign
        # `compressor.model = FakeCrossEncoder()` without loading it.
        self.model_name = model_name
        self._model = model

        # Top-scoring sentences (or table rows) selected per chunk,
        # before their neighbours and qualifiers are added.
        self.max_sentences_per_doc = max_sentences_per_doc
        # Shorter sentences are not scored, but are still kept as
        # neighbours or qualifiers ("Not in Europe.").
        self.min_sentence_chars = min_sentence_chars
        self.max_total_chars = max_total_chars
        # Sentences kept on each side of a selected sentence.
        self.window = window
        self.batch_size = batch_size

    @property
    def model(self):
        if self._model is None:
            self._model = CrossEncoder(self.model_name, device="cpu")
        return self._model

    @model.setter
    def model(self, value):
        self._model = value

    # Splitting -----------------------------------------------------------

    def split_sentences(self, text):
        """All sentences, in order (short ones included)."""
        return [
            sentence.strip()
            for sentence in _SENTENCE_END.split(text.strip())
            if sentence.strip()
        ]

    @staticmethod
    def _split_table(text):
        """(header lines, data rows) of a pipe table."""
        lines = [line for line in text.splitlines() if line.strip()]
        header = []
        if lines and _PIPE_ROW.match(lines[0]):
            header.append(lines[0])
            if len(lines) > 1 and _TABLE_SEPARATOR.match(lines[1]):
                header.append(lines[1])
        return header, lines[len(header):]

    # Selection -----------------------------------------------------------

    def _group(self, anchor, units):
        """The anchor plus its window, qualifiers and antecedents."""

        group = set(range(
            max(0, anchor - self.window),
            min(len(units), anchor + self.window + 1),
        ))

        changed = True
        while changed:
            changed = False
            for index in list(group):
                following = index + 1
                if (following < len(units) and following not in group
                        and _QUALIFIER_START.match(units[following])):
                    group.add(following)
                    changed = True
                if index > 0 and index - 1 not in group and _DEPENDENT_START.match(units[index]):
                    group.add(index - 1)
                    changed = True

        return group

    def _select(self, units, scores, scorable, remaining, *, groups=True):
        """Indices of units to keep, in document order."""

        anchors = sorted(scorable, key=lambda i: float(scores[i]), reverse=True)
        anchors = anchors[: self.max_sentences_per_doc]

        selected = set()
        used = 0

        for anchor in anchors:
            group = self._group(anchor, units) if groups else {anchor}
            new = group - selected
            # +5 per unit covers the joining space and a " ... " gap.
            cost = sum(len(units[i]) + 5 for i in new)
            # A group is atomic: never keep a sentence without the
            # qualification or context it needs.
            if used + cost > remaining:
                continue
            selected |= new
            used += cost

        return sorted(selected)

    @staticmethod
    def _join(units, indices):
        """Join kept units; " ... " marks text that was left out."""
        parts = []
        for position, index in enumerate(indices):
            if position and index != indices[position - 1] + 1:
                parts.append("...")
            parts.append(units[index])
        return " ".join(parts)

    # Compression ---------------------------------------------------------

    def compress(self, query, documents):

        plans = []
        pairs = []

        # 1. Plan each document and collect every pair to score.
        for doc in documents:
            content = doc.get("content") or doc.get("page_content") or ""
            kind = content_kind(content, doc.get("metadata"))
            plan = {"doc": doc, "content": content, "kind": kind, "offset": len(pairs)}

            if kind == PROSE:
                units = self.split_sentences(content)
                plan["units"] = units
                plan["scorable"] = [
                    i for i, unit in enumerate(units)
                    if len(unit) >= self.min_sentence_chars
                ]
                pairs.extend((query, units[i]) for i in plan["scorable"])

            elif kind == TABLE:
                header, rows = self._split_table(content)
                if header and len(rows) > self.max_sentences_per_doc:
                    plan["header"], plan["units"] = header, rows
                    plan["scorable"] = list(range(len(rows)))
                    context = " ".join(header[:1])
                    pairs.extend((query, f"{context} {row}") for row in rows)
                # else: small table or CSV row: kept whole

            plans.append(plan)

        # 2. One batched cross-encoder call for the whole request.
        all_scores = np.empty(0)
        if pairs:
            all_scores = np.asarray(
                self.model.predict(pairs, batch_size=self.batch_size)
            ).reshape(-1)

        # 3. Select within each document, in rank order, under budget.
        compressed_documents = []
        remaining_chars = self.max_total_chars

        for plan in plans:
            if remaining_chars <= 0:
                break

            content, units = plan["content"], plan.get("units")

            if units is None:
                # Code, CSV rows and small tables are never cut.
                if not content.strip() or len(content) > remaining_chars:
                    continue
                compressed_content, strategy, kept = content, "passthrough", None

            else:
                scorable = plan["scorable"]
                scores = np.full(len(units), -np.inf)
                scores[scorable] = all_scores[plan["offset"]: plan["offset"] + len(scorable)]

                if plan["kind"] == PROSE:
                    indices = self._select(units, scores, scorable, remaining_chars)
                    compressed_content = self._join(units, indices)
                    strategy = "sentences"
                else:
                    header = plan["header"]
                    budget = remaining_chars - sum(len(h) + 1 for h in header)
                    indices = self._select(units, scores, scorable, budget, groups=False)
                    compressed_content = "\n".join(header + [units[i] for i in indices]) if indices else ""
                    strategy = "table_rows"
                kept = len(indices)

            if not compressed_content:
                continue

            result = deepcopy(plan["doc"])

            # Preserve the original chunk identity and metadata.
            result["content"] = compressed_content

            result["compression"] = {
                "kind": plan["kind"],
                "strategy": strategy,
                "original_chars": len(content),
                "compressed_chars": len(compressed_content),
                "compression_ratio": round(
                    len(compressed_content) / max(len(content), 1),
                    3
                ),
                "selected_sentence_count": kept,
            }

            compressed_documents.append(result)
            remaining_chars -= len(compressed_content)

        return compressed_documents
