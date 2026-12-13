
# from langchain_ollama import ChatOllama
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_core.output_parsers import StrOutputParser

# from app.retrieval import RAGRetriever

# import os
# from dotenv import load_dotenv

# load_dotenv()


# # SYSTEM_PROMPT 
# # = """
# # You are an enterprise inventory forecasting assistant.

# # Your task is to answer questions using ONLY the
# # provided retrieved context.

# # Rules:

# # 1. Do not use outside knowledge.
# # 2. Do not invent facts, figures or assumptions.
# # 3. If the context does not contain enough information,
# #    respond with:
# #    "I cannot determine this from the available documents."
# # 4. Cite supporting sources using [S1], [S2], etc.
# # 5. Preserve exact numerical values from the context.
# # 6. Distinguish facts from recommendations.
# # 7. Do not claim that information exists in a source
# #    unless it is actually present in that source.

# # Write clear, concise professional answers.
# # """

# SYSTEM_PROMPT = """
# You are an enterprise inventory forecasting assistant.

# Answer questions using ONLY the retrieved context.

# STRICT RULES:

# 1. Never invent facts, figures or assumptions.

# 2. Every factual claim must be supported by
#    at least one specific source.

# 3. Cite only the source that directly supports
#    the associated claim.

# 4. Never claim that multiple sources support
#    a statement unless each source independently
#    contains that information.

# 5. Do not cite sources that merely discuss
#    a related topic.

# 6. If the context does not contain sufficient
#    evidence, respond:
#    "I cannot determine this from the available documents."

# 7. Preserve numerical values exactly.

# 8. Avoid repeating the same answer.

# 9. Do not introduce external knowledge.

# 10. Keep answers concise and professional.

# CITATION FORMAT:

# Use [S1], [S2], etc.

# Place the citation immediately after the
# factual statement it supports.

# If only one source supports a claim,
# cite only that source.
# """


# PROMPT = ChatPromptTemplate.from_messages([
#     ("system", SYSTEM_PROMPT),
#     (
#         "human",
#         """
#         Retrieved context:

#         {context}

#         User question:
#         {question}

#         Provide an evidence-grounded answer with citations.
#         """
#     )
# ])


# class RAGGeneration:

#     def __init__(self):

#         self.retriever = RAGRetriever()

#         self.llm = ChatOllama(
#             model=os.getenv("LLM_MODEL"),
#             base_url=os.getenv("OLLAMA_BASE_URL"),
#             temperature=0
#         )

#         self.chain = (
#             PROMPT
#             | self.llm
#             | StrOutputParser()
#         )

#     def ask(self, question: str, k: int = 3):

#         if not question.strip():
#             raise ValueError("Question cannot be empty")

#         # Step 1: Retrieve relevant chunks
#         results = self.retriever.retrieve(
#             question,
#             k=k
#         )

#         if not results:
            
#             return {
#         "question": question,
#         "answer": (
#             "I cannot determine this from "
#             "the available documents."
#         ),
#         "sources": [],
#         "retrieved_contexts": []
#     }

#         # Step 2: Build context with source identifiers
#         context_parts = []
#         sources = []

#         for result in results:

#             source_id = f"S{result['rank']}"

#             context_parts.append(
#                 f"""
#                 [{source_id}]
#                 Source: {result['source']}
#                 Character index: {result['start_index']}

#                 Content:
#                 {result['content']}
#                 """
#             )

#             sources.append({
#                 "source_id": source_id,
#                 "source": result["source"],
#                 "start_index": result["start_index"],
#                 "similarity_score": result["score"]
#             })

#         context = "\n\n".join(context_parts)

#         # Step 3: Generate answer
#         answer = self.chain.invoke({
#             "context": context,
#             "question": question
#         })

#         return {
#             "question": question,
#             "answer": answer,
#             "sources": sources,
#     "retrieved_contexts": [
#         result["content"] for result in results
#     ]
#         }


# if __name__ == "__main__":

#     rag = RAGGeneration()

#     questions = [
#         "Which algorithm is used for demand forecasting?",
#         "How many SKUs are supported?",
#         "What evaluation metrics are used?",
#         "What is the purpose of inventory optimization?",
#         "Which database is used for customer authentication?"
#     ]

#     for question in questions:

#         print("\n" + "=" * 70)
#         print("QUESTION:", question)

#         result = rag.ask(question)

#         print("\nANSWER:")
#         print(result["answer"])

#         print("\nSOURCES:")

#         for source in result["sources"]:
#             print(source)







import os
import time
from dataclasses import asdict, replace

import langsmith

from app.observability.prompt_versioning import load_prompt
from app.observability.langsmith_config import rag_trace_metadata, rag_trace_tags
from app.observability.llm_usage import record_llm_usage
from app.observability.metrics import GENERATION_DURATION
from app.retrieval.query_rewriter import QueryRewriter
from app.retrieval.query_router import QueryRouter
from app.retrieval.retrieval_dispatcher import RetrievalDispatcher
from app.observability.timing import measure_time
from dotenv import load_dotenv

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.core.config import settings
from app.generation_service import generate_grounded_answer
from app.reranking import RAGReranker
from app.retrieval.contextual_compression import ContextualCompressor
from app.retrieval.evidence_guard import (
    ABSTENTION,
    enforce_grounding,
)
from app.security.pii import redact_and_record
from app.retrieval.orchestration_config import RetrievalConfig
from app.retrieval.orchestrator import AdvancedRetrievalOrchestrator

load_dotenv()


# Bump whenever SYSTEM_PROMPT or PROMPT changes: traces, evaluation
# reports and experiments are compared per prompt version.
# RAG_PROMPT_VERSION selects another prompt file for an experiment;
# the release manifest pins the released one. v2 adds the personal
# information rules and forbids copying the context's Source/Content lines.
PROMPT_VERSION = os.getenv("RAG_PROMPT_VERSION", "rag_prompt_v2")

# The system prompt lives in prompts/<PROMPT_VERSION>.txt; its SHA-256
# identifies the exact prompt in traces, evaluations and releases.
SYSTEM_PROMPT = load_prompt(PROMPT_VERSION)


PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    (
        "human",
        """
Retrieved context:

{context}

User question:
{question}

Provide an evidence-grounded answer with citations.
"""
    )
])


class RAGGeneration:
    """Grounded answering on top of AdvancedRetrievalOrchestrator.

    Retrieval (rewriting, routing, retrieval, reranking, compression)
    is orchestrated in app/retrieval/orchestrator.py. This class owns
    the components, sends the ORIGINAL question with the retrieved
    evidence to the LLM, and enforces citations and abstention.
    """

    # A component left as None disables its stage.
    query_rewriter: QueryRewriter | None = None
    query_router: QueryRouter | None = None
    dispatcher: RetrievalDispatcher | None = None
    compressor: ContextualCompressor | None = None
    # None: RetrievalConfig.from_settings() at query time.
    config: RetrievalConfig | None = None

    def __init__(self):

        print("Initializing hybrid retrieval and reranking...")

        self.config = RetrievalConfig.from_settings()

        if self.config.enable_query_rewriting:
            self.query_rewriter = QueryRewriter()

        # HybridRetriever + CrossEncoder are initialized inside
        # RAGReranker.
        self.reranker = RAGReranker()

        if self.config.enable_compression:
            # Created once with the service and shares the reranker's
            # already-loaded cross-encoder (the same model).
            self.compressor = ContextualCompressor(
                max_sentences_per_doc=settings.COMPRESSION_MAX_SENTENCES_PER_DOC,
                max_total_chars=self.config.max_context_chars,
                model=self.reranker.model,
            )

        if self.config.enable_routing:
            self.query_router = QueryRouter()
            self.dispatcher = RetrievalDispatcher.from_hybrid(
                self.reranker.retriever, self.config
            )

        self.llm = ChatOllama(
            model=settings.LLM_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=0,
            # ChatOllama has no `timeout` field (it is silently ignored);
            # the timeout must reach the underlying HTTP client.
            client_kwargs={
                "timeout": float(settings.OLLAMA_TIMEOUT_SECONDS),
            },
        )

        # No output parser: the message carries the token usage Ollama reports.
        self.chain = PROMPT | self.llm

        print("RAG generation service initialized.")

    def orchestrator(self, config: RetrievalConfig | None = None) -> AdvancedRetrievalOrchestrator:
        """The retrieval pipeline over this service's components
        (cheap: no model is loaded here)."""

        return AdvancedRetrievalOrchestrator(
            config or self.config or RetrievalConfig.from_settings(),
            hybrid_retriever=self.reranker.retriever,
            query_rewriter=self.query_rewriter,
            query_router=self.query_router,
            retrieval_dispatcher=self.dispatcher,
            reranker=self.reranker,
            compressor=self.compressor,
        )

    @staticmethod
    def _get_metadata_value(metadata, *keys, default=None):
        """Read a metadata field using alternative key names."""
        for key in keys:
            value = metadata.get(key)
            if value is not None:
                return value
        return default

    def ask(
        self,
        question: str,
        k: int = 3,
        candidate_k: int = 10,
        *,
        tenant_id: str,
        history=None,
        config: RetrievalConfig | None = None,
    ):
        # tenant_id is required and must come from the
        # authenticated user; retrieval only sees that tenant.
        # history: recent conversation turns, used only to rewrite the
        # question into a standalone search query.
        # config: per-call override (evaluation experiments).

        base = config or self.config or RetrievalConfig.from_settings()
        retrieval_config = asdict(base)

        # One root trace per request: retrieval stage spans and the
        # LangChain runs nest under it. Inputs, outputs and metadata
        # carry no question, document text or raw tenant ID; stage
        # latencies are added as metadata (visible even when content
        # is hidden).
        with langsmith.trace(
            name="enterprise_rag_query",
            run_type="chain",
            inputs={"question_chars": len(question or ""), "top_k": k},
            tags=rag_trace_tags(retrieval_config),
            metadata=rag_trace_metadata(
                tenant_id=tenant_id,
                llm_model=settings.LLM_MODEL,
                prompt_version=PROMPT_VERSION,
                retrieval_config=retrieval_config,
            ),
        ) as run:
            result = self._ask(
                question, k, candidate_k,
                tenant_id=tenant_id, history=history, config=base,
            )
            summary = _trace_summary(result)
            run.add_metadata(summary)
            run.end(outputs=summary)

        return result

    def _ask(
        self,
        question: str,
        k: int,
        candidate_k: int,
        *,
        tenant_id: str,
        history,
        config: RetrievalConfig,
    ):
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if k < 1 or candidate_k < 1:
            raise ValueError("k and candidate_k must be positive.")

        config = replace(config, rerank_k=k, retrieval_k=max(candidate_k, k))

        # Stages 0-1: rewrite, route, retrieve, rerank, compress.
        retrieval = self.orchestrator(config).retrieve(
            question, tenant_id, history=history
        )
        meta = retrieval.retrieval_metadata

        result = {
            "question": question,
            "search_query": retrieval.rewritten_query or question,
            "query_rewritten": meta["query_rewritten"],
            "routing_strategy": retrieval.strategy if meta["routed"] else None,
            "retrieval_method": meta["retrieval_method"],
            "fallback_used": meta["rerank_fallback_used"],
            "candidates_retrieved": retrieval.candidates_retrieved,
            "retrieval_metadata": meta,
        }

        if not retrieval.documents:
            # No evidence: abstain without calling the LLM.
            return {
                **result,
                "answer": ABSTENTION,
                "abstained": True,
                "sources": [],
                "retrieved_contexts": [],
                "final_context_count": 0,
                "pii_redacted": False,
                "pii_redactions": {"context": 0, "answer": 0},
            }

        # Stage 2: Construct evidence context and source metadata
        context_parts = []
        sources = []
        retrieved_contexts = []
        context_redactions = 0

        for final_rank, document in enumerate(retrieval.documents, start=1):

            metadata = document.metadata
            source_id = f"S{final_rank}"

            source_name = self._get_metadata_value(
                metadata,
                "source",
                "file_name",
                "filename",
                default="Unknown"
            )

            start_index = self._get_metadata_value(
                metadata,
                "start_index",
                default=None
            )

            # PII never reaches the LLM, also for chunks indexed before
            # ingestion-time redaction existed.
            content = document.content
            if settings.PII_REDACTION_ENABLED:
                content, redacted = redact_and_record(content, stage="context")
                context_redactions += redacted

            context_parts.append(
                f"""
[{source_id}]
Source: {source_name}
Character index: {start_index}

Content:
{content}
"""
            )

            retrieved_contexts.append(content)

            sources.append({
                "source_id": source_id,
                "source": source_name,
                "start_index": start_index,
                # Separate scores: Qdrant (hybrid), multi-query RRF and
                # cross-encoder logit are on different scales.
                "hybrid_score": document.retrieval_score,
                "fusion_score": document.fusion_score,
                "rerank_score": document.rerank_score,
                "original_retrieval_rank": document.retrieval_rank,
                # Identity of the ORIGINAL chunk, even when its content
                # was compressed to a few sentences.
                "document_id": metadata.get("document_id"),
                "document_version": metadata.get("document_version"),
                "chunk_index": metadata.get("chunk_index"),
                "chunk_id": document.id or None,
                "compressed": document.compression is not None,
            })

        context = "\n\n".join(context_parts)

        # Stage 3: Grounded generation from the ORIGINAL question. An
        # Ollama outage raises DependencyUnavailable (503); other
        # errors propagate as-is.
        started = time.perf_counter()
        with measure_time("llm_generation", GENERATION_DURATION, "generation"):
            message = generate_grounded_answer(
                self.chain,
                {
                    "context": context,
                    "question": question
                },
                config={
                    "run_name": "llm_generation",
                    "tags": ["generation", PROMPT_VERSION],
                },
            )
        meta["generation_ms"] = round((time.perf_counter() - started) * 1000, 1)
        answer = message if isinstance(message, str) else message.content
        usage = record_llm_usage(
            message,
            provider="ollama",
            model=settings.LLM_MODEL,
            prompt_chars=len(SYSTEM_PROMPT) + len(context) + len(question),
            duration_ms=meta["generation_ms"],
        )

        # Stage 4: An answer that cites none of the supplied sources, or
        # cites one that does not exist, is not grounded: abstain.
        abstained = False
        if settings.REQUIRE_CITATIONS:
            answer, abstained = enforce_grounding(answer, len(sources))

        # Stage 5: Last line of defence: personal information the model
        # still produced (or reconstructed) is redacted from the answer.
        answer_redactions = 0
        if settings.PII_REDACTION_ENABLED:
            answer, answer_redactions = redact_and_record(answer, stage="answer")

        return {
            **result,
            "answer": answer,
            "abstained": abstained,
            "sources": sources,
            "retrieved_contexts": retrieved_contexts,
            "final_context_count": len(sources),
            "llm_usage": usage,
            "pii_redacted": answer_redactions > 0,
            "pii_redactions": {
                "context": context_redactions,
                "answer": answer_redactions,
            },
        }


def _trace_summary(result: dict) -> dict:
    """Counts, flags and per-stage latency of one request (no text)."""

    meta = result.get("retrieval_metadata", {})
    stage_ms = {
        key: value for key, value in meta.items() if key.endswith("_ms")
    }
    return {
        "abstained": result.get("abstained"),
        "answer_chars": len(result.get("answer") or ""),
        "source_count": len(result.get("sources") or []),
        "candidates_retrieved": result.get("candidates_retrieved"),
        "retrieval_method": result.get("retrieval_method"),
        "routing_strategy": result.get("routing_strategy"),
        "query_rewritten": result.get("query_rewritten"),
        "rerank_fallback_used": result.get("fallback_used"),
        "context_characters": meta.get("context_characters"),
        **{
            f"pii_redactions_{stage}": count
            for stage, count in (result.get("pii_redactions") or {}).items()
        },
        **{
            key: (result.get("llm_usage") or {}).get(key)
            for key in ("input_tokens", "output_tokens", "token_source")
        },
        **stage_ms,
        "total_ms": round(sum(stage_ms.values()), 1),
    }


if __name__ == "__main__":

    from app.observability.logging_config import configure_logging
    from app.evaluation.tenant import get_evaluation_tenant_id

    configure_logging()

    rag = RAGGeneration()

    questions = [
        "Which algorithm is used for demand forecasting?",
        "How many SKUs and locations are supported?",
        "What evaluation metrics are used?",
        "What is the purpose of inventory optimization?",
        "Which database is used for customer authentication?"
    ]

    for question in questions:

        print("\n" + "=" * 70)
        print("QUESTION:", question)

        result = rag.ask(
            question,
            k=3,
            candidate_k=10,
            tenant_id=get_evaluation_tenant_id(),
        )

        print("\nANSWER:")
        print(result["answer"])

        print("\nRETRIEVAL METHOD:")
        print(result["retrieval_method"])

        print("\nSOURCES:")

        for source in result["sources"]:
            print(source)
