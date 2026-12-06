"""Production behaviour of contextual compression and the evidence
guards: sentence windows, tables and code, qualifiers, tenant checks,
batching and abstention. A keyword-overlap scorer stands in for the
cross-encoder; real relevance quality is not measured here."""

from unittest.mock import Mock

import pytest

from app.generation import RAGGeneration
from app.reranking import RAGReranker
from app.retrieval.contextual_compression import (
    CODE,
    PROSE,
    TABLE,
    ContextualCompressor,
    content_kind,
)
from app.retrieval.evidence_guard import (
    ABSTENTION,
    drop_foreign_documents,
    enforce_grounding,
)

TENANT = "00000000-0000-0000-0000-00000000000a"
OTHER_TENANT = "00000000-0000-0000-0000-00000000000b"


class KeywordScorer:
    """Score = shared lowercase words; records every predict call."""

    def __init__(self):
        self.calls = []

    def predict(self, pairs, batch_size=None):
        self.calls.append(len(pairs))
        return [
            len(set(q.lower().replace("?", "").split()) & set(t.lower().replace(".", "").split()))
            for q, t in pairs
        ]


def compressor(**kwargs):
    c = ContextualCompressor(**kwargs)
    c.model = KeywordScorer()
    return c


def doc(content, **metadata):
    return {"content": content, "metadata": {"tenant_id": TENANT, **metadata}}


def compressed(c, query, content, **metadata):
    out = c.compress(query, [doc(content, **metadata)])
    return out[0]["content"] if out else None


# 1. Sentence windows ------------------------------------------------------

PROSE_TEXT = (
    "Inventory reviews happen every Monday morning. "
    "Weekly demand forecasts drive store replenishment orders. "
    "Planners approve exceptions manually in the portal. "
    "The office canteen opens at eight o'clock. "
    "Parking is available behind the main building."
)


def test_window_keeps_adjacent_sentences():
    out = compressed(compressor(max_sentences_per_doc=1, window=1), "demand forecasts", PROSE_TEXT)

    assert out == (
        "Inventory reviews happen every Monday morning. "
        "Weekly demand forecasts drive store replenishment orders. "
        "Planners approve exceptions manually in the portal."
    )


def test_gaps_between_kept_sentences_are_marked():
    out = compressed(
        compressor(max_sentences_per_doc=2, window=0),
        "inventory reviews parking", PROSE_TEXT,
    )

    assert out == (
        "Inventory reviews happen every Monday morning. ... "
        "Parking is available behind the main building."
    )


def test_dependent_sentence_keeps_its_antecedent():
    text = (
        "Snowflake stores the sales history tables. "
        "The canteen menu changes weekly on Fridays. "
        "LightGBM is the primary forecasting algorithm. "
        "It is retrained every night on fresh data."
    )

    out = compressed(compressor(max_sentences_per_doc=1, window=0), "retrained every night", text)

    assert out == (
        "LightGBM is the primary forecasting algorithm. "
        "It is retrained every night on fresh data."
    )


# 3. Negation and qualifications -----------------------------------------

def test_following_qualifier_is_never_separated():
    text = (
        "Returns are accepted within thirty days of purchase. "
        "Except for clearance items and gift cards. "
        "Our stores open at nine every weekday morning."
    )

    out = compressed(compressor(max_sentences_per_doc=1, window=0), "returns accepted days", text)

    assert out == (
        "Returns are accepted within thirty days of purchase. "
        "Except for clearance items and gift cards."
    )


def test_short_qualifier_survives_the_length_filter():
    text = (
        "Same-day delivery is offered for all online orders. "
        "Not in Europe. "
        "Gift wrapping costs two dollars per item ordered."
    )

    out = compressed(compressor(max_sentences_per_doc=1, window=0), "same-day delivery orders", text)

    assert "Not in Europe." in out


def test_negation_inside_a_sentence_is_kept_verbatim():
    text = "The forecast does not include promotional uplift for new stores. Other text here is irrelevant."

    out = compressed(compressor(max_sentences_per_doc=1, window=0), "forecast promotional uplift", text)

    assert out.startswith("The forecast does not include promotional uplift")


def test_group_that_does_not_fit_the_budget_is_dropped_whole():
    text = (
        "Returns are accepted within thirty days of purchase. "
        "Except for clearance items and gift cards bought on sale."
    )
    first_sentence_only = len("Returns are accepted within thirty days of purchase.") + 5

    out = compressed(
        compressor(max_sentences_per_doc=1, window=0, max_total_chars=first_sentence_only),
        "returns accepted", text,
    )

    assert out is None  # never the rule without its exception


# 2. Tables and code -----------------------------------------------------

PIPE_TABLE = "\n".join([
    "| region | metric | value |",
    "|--------|--------|-------|",
    "| north  | MAE    | 4.1   |",
    "| north  | RMSE   | 6.3   |",
    "| south  | MAE    | 3.8   |",
    "| south  | RMSE   | 5.9   |",
    "| east   | WAPE   | 12.0  |",
    "| west   | WAPE   | 10.4  |",
])


@pytest.mark.parametrize("content, metadata, kind", [
    (PROSE_TEXT, {}, PROSE),
    (PIPE_TABLE, {}, TABLE),
    ("sku: 100045\nstore: 17\nunits: 40", {}, TABLE),
    ("anything", {"file_type": "csv"}, TABLE),
    ("SELECT sku, SUM(units) FROM sales WHERE store = 17 GROUP BY sku;", {}, CODE),
    ("```python\nprint('x')\n```", {}, CODE),
    ("def forecast(x):\n    model = load()\n    return model.predict(x)\nimport os", {}, CODE),
    ("Please select the items you want from the list below.", {}, PROSE),
])
def test_content_kind(content, metadata, kind):
    assert content_kind(content, metadata) == kind


def test_table_keeps_header_and_best_rows():
    out = compressed(compressor(max_sentences_per_doc=2), "south MAE RMSE", PIPE_TABLE)

    lines = out.splitlines()
    assert lines[:2] == PIPE_TABLE.splitlines()[:2]  # header + separator
    assert lines[2:] == ["| south  | MAE    | 3.8   |", "| south  | RMSE   | 5.9   |"]


@pytest.mark.parametrize("content, metadata", [
    ("SELECT sku, SUM(units) FROM sales WHERE store = 17 GROUP BY sku;", {}),
    ("def forecast(x):\n    model = load()\n    return model.predict(x)\nimport os", {}),
    ("sku: 100045\nstore: 17\nunits: 40", {"file_type": "csv"}),
])
def test_code_and_rows_are_never_cut(content, metadata):
    c = compressor(max_sentences_per_doc=1, window=0)

    out = c.compress("units per sku", [doc(content, **metadata)])

    assert out[0]["content"] == content
    assert out[0]["compression"]["strategy"] == "passthrough"


# 5. Latency: one batched scoring call -----------------------------------

def test_all_documents_are_scored_in_one_batch():
    c = compressor()

    c.compress("demand forecasts", [doc(PROSE_TEXT), doc(PROSE_TEXT), doc(PIPE_TABLE)])

    assert c.model.calls == [5 + 5 + 6]  # one call: sentences + table rows


# 4. Tenant isolation ----------------------------------------------------

def test_foreign_and_unlabelled_chunks_are_dropped():
    own = doc("ours")
    foreign = {"content": "theirs", "metadata": {"tenant_id": OTHER_TENANT}}
    unlabelled = {"content": "unknown", "metadata": {}}

    assert drop_foreign_documents([own, foreign, unlabelled], TENANT) == [own]


# 6. Abstention ----------------------------------------------------------

@pytest.mark.parametrize("answer, expected, abstained", [
    ("LightGBM is used [S1].", "LightGBM is used [S1].", False),
    ("LightGBM is used.", ABSTENTION, True),                   # no citation
    ("LightGBM is used [S3].", ABSTENTION, True),              # only 2 sources
    ("Uses LightGBM [S1] and Snowflake [S0].", ABSTENTION, True),
    (ABSTENTION, ABSTENTION, True),
])
def test_enforce_grounding(answer, expected, abstained):
    assert enforce_grounding(answer, source_count=2) == (expected, abstained)


@pytest.fixture
def rag():
    reranker = RAGReranker.__new__(RAGReranker)
    reranker.model = Mock()
    reranker.retriever = Mock()

    service = RAGGeneration.__new__(RAGGeneration)
    service.reranker = reranker
    service.compressor = compressor(max_sentences_per_doc=1, window=0)
    service.chain = Mock()
    return service


def chunk(content, tenant=TENANT, index=0):
    return {
        "rank": index + 1, "score": 1.0, "content": content,
        "metadata": {"tenant_id": tenant, "source": f"{index}.txt", "chunk_index": index},
    }


def test_foreign_chunk_never_reaches_the_prompt(rag):
    rag.reranker.retriever.retrieve.return_value = [
        chunk("Our forecast uses LightGBM models.", index=0),
        chunk("Confidential pricing of another tenant.", tenant=OTHER_TENANT, index=1),
    ]
    rag.reranker.model.predict.return_value = [0.5, 0.9]
    rag.chain.invoke.return_value = "LightGBM [S1]."

    result = rag.ask("Which forecast model?", k=2, tenant_id=TENANT)

    prompt = rag.chain.invoke.call_args.args[0]["context"]
    assert "Confidential" not in prompt
    assert [s["source"] for s in result["sources"]] == ["0.txt"]


def test_uncited_answer_becomes_an_abstention(rag):
    rag.reranker.retriever.retrieve.return_value = [chunk("The canteen opens at eight o'clock daily.")]
    rag.reranker.model.predict.return_value = [0.1]
    rag.chain.invoke.return_value = "The forecast uses ARIMA."  # invented, uncited

    result = rag.ask("Which forecast model?", k=1, tenant_id=TENANT)

    assert result["answer"] == ABSTENTION
    assert result["abstained"] is True


def test_no_evidence_abstains_without_calling_the_llm(rag):
    rag.reranker.retriever.retrieve.return_value = [
        chunk("Theirs.", tenant=OTHER_TENANT),
    ]
    rag.reranker.model.predict.return_value = [0.9]

    result = rag.ask("Which forecast model?", k=1, tenant_id=TENANT)

    assert result["answer"] == ABSTENTION
    assert result["abstained"] is True
    rag.chain.invoke.assert_not_called()
