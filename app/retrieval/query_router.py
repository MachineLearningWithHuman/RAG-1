import logging
import time

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from app.core.config import settings
from app.observability.metrics import QUERY_ROUTES, ROUTING_DURATION
from app.retrieval.router_schema import QueryRoute, RetrievalStrategy
from app.retrieval.rule_router import classify_simple_query

logger = logging.getLogger(__name__)


class QueryRouter:

    def __init__(self):

        self.llm = ChatOllama(
            model=settings.LLM_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=0,
            # ChatOllama has no `timeout` field (it is silently ignored);
            # the timeout must reach the underlying HTTP client.
            client_kwargs={
                "timeout": float(settings.QUERY_ROUTING_TIMEOUT_SECONDS),
            },
        )

        self.structured_llm = self.llm.with_structured_output(
            QueryRoute
        )

        self.prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """
                You are an enterprise RAG query routing engine.

                Select exactly one retrieval strategy.

                Strategies:

                1. sparse: ONLY exact-match lookups of an
                   identifier: product or SKU codes, order or
                   ticket numbers, error codes, quoted strings.
                   A technical term or product name (such as
                   LightGBM or Snowflake) is NOT a reason to
                   choose sparse.

                2. dense: requests to explain or describe a
                   concept, how or why something works.

                3. hybrid: specific factual questions about the
                   organisation's systems (what, which, how many).
                   This is the default.

                4. multi_query: questions that compare things or
                   ask about several distinct subtopics at once.

                5. metadata_filtered: questions that name a
                   specific document or file to search in.

                Examples:
                - "Status of order ORD-55821" -> sparse
                - "Why does safety stock reduce stockouts?" -> dense
                - "Which team owns the pricing service?" -> hybrid
                - "Contrast the replenishment and pricing
                   pipelines and their SLAs" -> multi_query
                - "Summarise the onboarding guide document"
                   -> metadata_filtered

                If unsure, choose hybrid.
                Do not answer the user's question.
                """
            ),
            (
                "human",
                "User question: {question}"
            ),
        ])

        self.chain = self.prompt | self.structured_llm

    def route(self, question: str) -> QueryRoute:
        return self.route_with_method(question)[0]

    def route_with_method(self, question: str) -> tuple[QueryRoute, str]:
        """(route, method): method is "rule", "llm" or "fallback".

        Clear cases are decided by deterministic rules without a model
        call; ambiguous ones go to the LLM; any LLM failure or unusable
        output falls back to hybrid retrieval.
        """

        started = time.perf_counter()
        route, method = self._decide(question)
        QUERY_ROUTES.labels(strategy=route.strategy.value, method=method).inc()
        ROUTING_DURATION.labels(method=method).observe(time.perf_counter() - started)
        return route, method

    def _decide(self, question: str) -> tuple[QueryRoute, str]:

        strategy = classify_simple_query(question)
        if strategy is not None:
            return QueryRoute(
                strategy=strategy,
                reason="Matched a deterministic routing rule",
                complexity="simple",
            ), "rule"

        try:
            route = self.chain.invoke({
                "question": question
            })
        except Exception as exc:  # noqa: BLE001 - routing is optional
            # Never log the question; the error type is enough.
            logger.warning(
                "LLM routing failed; using hybrid retrieval",
                extra={"error_type": type(exc).__name__},
            )
            route = None

        if isinstance(route, QueryRoute):
            return route, "llm"

        # Safe fallback: use hybrid retrieval.
        return QueryRoute(
            strategy=RetrievalStrategy.HYBRID,
            reason="Router unavailable; using hybrid fallback",
            complexity="moderate",
        ), "fallback"