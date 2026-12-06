import logging
import re

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from app.core.config import settings
from app.observability.metrics import QUERY_REWRITE_FALLBACKS

logger = logging.getLogger(__name__)

# A search query is one short line. Longer output means the model
# answered or explained instead of rewriting, so it is not used.
MAX_REWRITE_CHARS = 300
# "[specific system]", "<product name>": the model could not resolve a
# reference and invented a slot. Searching it would add noise terms.
_PLACEHOLDER = re.compile(r"\[[^\]]*\]|<[^>]*>")
_LABEL_PREFIX = re.compile(
    r"^(rewritten (search )?query|search query|query)\s*:\s*", re.IGNORECASE
)


class QueryRewriter:

    def __init__(self):
        self.llm = ChatOllama(
            model=settings.LLM_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=0,
            # ChatOllama ignores a `timeout` argument; the HTTP client's
            # timeout must go in client_kwargs.
            client_kwargs={
                "timeout": float(settings.QUERY_REWRITE_TIMEOUT_SECONDS),
            },
        )

        self.prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """
                You are an expert search query optimizer.

                Rewrite the user's question into one clear,
                standalone search query.

                Rules:
                1. Preserve the original intent.
                2. Resolve ambiguous references when context
                   is provided.
                3. Use technical terminology where appropriate.
                4. Do not answer the question.
                5. Do not introduce unsupported facts.
                6. Return only the rewritten query.
                7. If no context is provided, keep pronouns and
                   references (such as "it" or "they") as written.
                   Never insert placeholders such as [system name].
                8. Do not add products, industries, platforms or
                   qualifiers that are not in the question or the
                   context.
                """
            ),
            (
                "human",
                """
                Conversation context:
                {context}

                User question:
                {question}

                Rewritten search query:
                """
            ),
        ])

        self.chain = self.prompt | self.llm

    def rewrite(
        self,
        question: str,
        context: str = "",
    ) -> str:

        result = self.chain.invoke({
            "question": question,
            "context": context.strip() or "(none)",
        })

        rewritten = result.content.strip()

        if not rewritten:
            return question

        return rewritten


def _clean(rewritten: str) -> str:
    """First non-empty line, without a label or surrounding quotes.

    A lead-in line such as "Here is the rewritten query:" is skipped.
    """
    for line in rewritten.splitlines():
        line = _LABEL_PREFIX.sub("", line.strip()).strip().strip("\"'`").strip()
        if line and not line.endswith(":"):
            return line
    return ""


def rewrite_with_fallback(
    rewriter: "QueryRewriter | None",
    question: str,
    context: str = "",
) -> tuple[str, bool]:
    """Return (search_query, rewritten).

    Rewriting only improves recall, so any failure (Ollama down, timeout,
    an empty, multi-paragraph or over-long output) falls back to the
    original question instead of failing the request. Generation reports
    a real Ollama outage on its own. Query text is never logged.
    """

    if rewriter is None:
        return question, False

    try:
        raw = rewriter.rewrite(question=question, context=context)
    except Exception as exc:  # noqa: BLE001 - optional stage, never fatal
        logger.warning(
            "Query rewriting failed; searching with the original question",
            extra={"error_type": type(exc).__name__},
        )
        QUERY_REWRITE_FALLBACKS.labels(reason="error").inc()
        return question, False

    search_query = _clean(raw or "")

    if not search_query:
        QUERY_REWRITE_FALLBACKS.labels(reason="empty").inc()
        return question, False

    if len(search_query) > MAX_REWRITE_CHARS or _PLACEHOLDER.search(search_query):
        QUERY_REWRITE_FALLBACKS.labels(reason="invalid").inc()
        return question, False

    return search_query, search_query != question.strip()