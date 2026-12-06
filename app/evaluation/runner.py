"""Run evaluation samples through a RAGService.

Every sample yields a result, including failed ones: a failure is
recorded with its error type and counted, never dropped silently.
Answerable and unanswerable samples are scored differently:
- answerable: the answer must cite only supplied sources ([S1]...),
  and must not be an abstention;
- unanswerable: the correct behaviour is to abstain.
"""

import re

from app.retrieval.evidence_guard import is_abstention

_CITATION = re.compile(r"\[S(\d+)\]")


def citation_valid(answer: str, source_count: int) -> bool:
    """At least one citation, and every cited [S#] was supplied."""
    cited = {int(number) for number in _CITATION.findall(answer)}
    return bool(cited) and all(1 <= number <= source_count for number in cited)


class RAGEvaluationRunner:

    def __init__(self, rag_service):
        self.rag_service = rag_service

    def run_sample(self, sample):
        """One RAG call; the record RAGAS scores, plus behaviour checks."""

        answerable = sample.get("expected_answerable", True)
        result = {
            "id": sample.get("id"),
            "category": sample.get("category"),
            "expected_answerable": answerable,
            "user_input": sample["question"],
            "reference": sample["ground_truth"],
            "reference_contexts": sample["reference_contexts"],
            "status": "ok",
            "error": None,
        }

        try:
            response = self.rag_service.answer(
                question=sample["question"]
            )
        except Exception as exc:  # noqa: BLE001 - recorded as a failed sample
            result.update(
                status="failed",
                error=f"rag_call: {type(exc).__name__}",
                response=None,
                retrieved_contexts=[],
            )
            return result

        answer = response["answer"]
        sources = response["sources"]
        abstained = response.get("abstained") or is_abstention(answer)

        result.update(
            response=answer,
            retrieved_contexts=[
                source["content"]
                for source in sources
                if source.get("content")
            ],
            sources=[source.get("metadata", {}) for source in sources],
            abstained=abstained,
            abstention_correct=abstained == (not answerable),
            # Only an actual answer can be checked for citations.
            citation_valid=(
                None if abstained else citation_valid(answer, len(sources))
            ),
            latency_ms=response.get("latency_ms"),
        )
        return result

    def run(self, samples) -> list[dict]:
        return [self.run_sample(sample) for sample in samples]
