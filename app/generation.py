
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







from app.observability.metrics import (
    GENERATION_DURATION,
    RERANK_DURATION,
    RETRIEVAL_DURATION,
)
from app.observability.timing import measure_time
import os
from dotenv import load_dotenv

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.core.config import settings
from app.generation_service import generate_grounded_answer
from app.reranking import RAGReranker
from app.retrieval.fallback import rerank_with_fallback

load_dotenv()


SYSTEM_PROMPT = """
You are an enterprise inventory forecasting assistant.

Answer questions using ONLY the retrieved context.

STRICT RULES:

1. Never invent facts, figures or assumptions.
2. Every factual claim must be supported by a specific source.
3. Cite only the source that directly supports the claim.
4. Never claim multiple sources support a statement unless
   each source independently contains that information.
5. Do not cite sources that merely discuss a related topic.
6. If the context does not contain sufficient evidence, respond:
   "I cannot determine this from the available documents."
7. Preserve numerical values exactly.
8. Avoid repeating the same answer.
9. Do not introduce external knowledge.
10. Keep answers concise and professional.

CITATION FORMAT:

Use [S1], [S2], etc.
Place the citation immediately after the factual statement.
If only one source supports a claim, cite only that source.
"""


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

    def __init__(self):

        print("Initializing hybrid retrieval and reranking...")

        # HybridRetriever + CrossEncoder are initialized inside
        # RAGReranker.
        self.reranker = RAGReranker()

        self.llm = ChatOllama(
            model=os.getenv("LLM_MODEL"),
            base_url=os.getenv("OLLAMA_BASE_URL"),
            temperature=0,
            # ChatOllama has no `timeout` field (it is silently ignored);
            # the timeout must reach the underlying HTTP client.
            client_kwargs={
                "timeout": float(settings.OLLAMA_TIMEOUT_SECONDS),
            },
        )

        self.chain = PROMPT | self.llm | StrOutputParser()

        print("RAG generation service initialized.")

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
    ):
        # tenant_id is required and must come from the
        # authenticated user; retrieval only sees that tenant.

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if k < 1 or candidate_k < 1:
            raise ValueError("k and candidate_k must be positive.")

        # Request ID comes from the request context (set by the API
        # middleware), so it is not passed to measure_time here.

        # Stage 1a: Hybrid candidate retrieval
        with measure_time("hybrid_retrieval", RETRIEVAL_DURATION, "retrieval"):
            candidates = self.reranker.retriever.retrieve(
                question,
                k=max(candidate_k, k),
                tenant_id=tenant_id,
            )

        # Stage 1b: Cross-encoder reranking; if the reranker is down,
        # the hybrid ranking is used instead (fallback_used=True).
        with measure_time("cross_encoder_reranking", RERANK_DURATION, "rerank"):
            ranking = rerank_with_fallback(
                self.reranker,
                question,
                candidates,
                k=k,
            )

        results = ranking["documents"]

        if not results:
            return {
                "question": question,
                "answer": (
                    "I cannot determine this from "
                    "the available documents."
                ),
                "sources": [],
                "retrieved_contexts": [],
                "retrieval_method": ranking["retrieval_method"],
                "fallback_used": ranking["fallback_used"],
                "candidates_retrieved": 0,
                "final_context_count": 0
            }

        # Stage 2: Construct evidence context and source metadata
        context_parts = []
        sources = []
        retrieved_contexts = []

        for final_rank, result in enumerate(results, start=1):

            metadata = result.get("metadata", {})
            content = result.get("content", "")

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

            hybrid_score = result.get("score")
            rerank_score = result.get("rerank_score")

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
                #"similarity_score": hybrid_score,
                "hybrid_score": hybrid_score,
                "rerank_score": rerank_score,
                "original_retrieval_rank": result.get("rank"),
            })

        context = "\n\n".join(context_parts)

        # Stage 3: Grounded generation. An Ollama outage raises
        # DependencyUnavailable (503); other errors propagate as-is.
        with measure_time("llm_generation", GENERATION_DURATION, "generation"):
            answer = generate_grounded_answer(self.chain, {
                "context": context,
                "question": question
            })

        # return {
        #     "question": question,
        #     "answer": answer,
        #     "sources": sources,
        #     "retrieved_contexts": retrieved_contexts,
        #     "retrieval_method": "hybrid_rrf + cross_encoder",
        #     "candidates_retrieved": min(
        #         candidate_k,
        #         len(results)
        #     ),
        #     "final_context_count": len(results)
        # }
        
        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "retrieved_contexts": retrieved_contexts,
            "retrieval_method": ranking["retrieval_method"],
            "fallback_used": ranking["fallback_used"],
            # Fallback results carry no candidate_count, so count the
            # candidates directly.
            "candidates_retrieved": len(candidates),
            "final_context_count": len(results)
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
