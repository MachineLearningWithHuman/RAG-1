"""RAGAS scoring with the local Ollama judge (RAGAS 0.4.4).

Uses the `ragas.metrics.collections` API, scored per sample with
`ascore()`. The older `ragas.evaluate()` path was checked against this
environment and is not used: with the Ollama judge adapters it returned
NaN for answer_relevancy (its legacy metric expects a different
embeddings interface) and names the precision column
`llm_context_precision_with_reference`.

Per sample and metric, the result is either a finite number in [0, 1]
or a recorded error: NaN, infinities, out-of-range values and
exceptions are failures, never treated as missing data.

Unanswerable samples are not scored by RAGAS (there is no reference
answer); their abstention is checked by the runner instead.
"""

import asyncio
import math

METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)


# Floating-point slack: RAGAS averages and cosine similarities land on
# values such as 1.0000000000000002. Those are 1.0, not invalid scores.
SCORE_TOLERANCE = 1e-9


def _finite_score(value):
    """A float in [0, 1], or raise ValueError.

    Values within SCORE_TOLERANCE of the range are rounding error and
    are clamped onto it; anything further outside is still rejected.
    """
    if value is None or isinstance(value, bool):
        raise ValueError(f"non-numeric score {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"non-finite score {value}")
    if not -SCORE_TOLERANCE <= value <= 1.0 + SCORE_TOLERANCE:
        raise ValueError(f"score {value} outside [0, 1]")
    return min(1.0, max(0.0, value))


class RAGASEvaluator:

    def __init__(self, llm=None, embeddings=None, metrics=None):
        """`metrics` maps metric name -> async callable(record) -> float;
        built from the RAGAS collections metrics when not given."""

        self.llm = llm
        self.embeddings = embeddings
        self._metrics = metrics

    def _build_metrics(self):
        from ragas.metrics.collections import (
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
            Faithfulness,
        )

        if self.llm is None or self.embeddings is None:
            from app.evaluation.ragas_models import judge_embeddings, judge_llm

            self.llm = self.llm or judge_llm
            self.embeddings = self.embeddings or judge_embeddings

        faithfulness = Faithfulness(llm=self.llm)
        relevancy = AnswerRelevancy(llm=self.llm, embeddings=self.embeddings)
        precision = ContextPrecision(llm=self.llm)
        recall = ContextRecall(llm=self.llm)

        async def score_faithfulness(record):
            return (await faithfulness.ascore(
                user_input=record["user_input"],
                response=record["response"],
                retrieved_contexts=record["retrieved_contexts"],
            )).value

        async def score_relevancy(record):
            return (await relevancy.ascore(
                user_input=record["user_input"],
                response=record["response"],
            )).value

        async def score_precision(record):
            return (await precision.ascore(
                user_input=record["user_input"],
                reference=record["reference"],
                retrieved_contexts=record["retrieved_contexts"],
            )).value

        async def score_recall(record):
            return (await recall.ascore(
                user_input=record["user_input"],
                reference=record["reference"],
                retrieved_contexts=record["retrieved_contexts"],
            )).value

        return {
            "faithfulness": score_faithfulness,
            "answer_relevancy": score_relevancy,
            "context_precision": score_precision,
            "context_recall": score_recall,
        }

    @staticmethod
    def scorable(record) -> bool:
        return record["status"] == "ok" and record["expected_answerable"]

    async def _score_record(self, metrics, record):
        scores, errors = {}, {}

        # Answerable question, but nothing was retrieved: every metric
        # is 0 (conservative; never skipped, which would inflate means).
        if not record["retrieved_contexts"]:
            return {name: 0.0 for name in metrics}, {}

        # Answerable question, but the system abstained: the context
        # metrics still measure retrieval; the answer metrics are 0 (an
        # abstention neither answers nor makes grounded claims).
        to_score = metrics
        if record.get("abstained"):
            scores = {"faithfulness": 0.0, "answer_relevancy": 0.0}
            to_score = {
                name: metric for name, metric in metrics.items() if name not in scores
            }

        for name, metric in to_score.items():
            try:
                scores[name] = _finite_score(await metric(record))
            except Exception as exc:  # noqa: BLE001 - recorded per sample
                errors[name] = f"{type(exc).__name__}: {str(exc)[:200]}"
        return scores, errors

    def run(self, records) -> list[dict]:
        """Add `scores` and `metric_errors` to every scorable record.

        All scoring runs on ONE event loop: the judge's async HTTP client
        must not outlive the loop it was used on.
        """

        metrics = self._metrics or self._build_metrics()

        async def score_all():
            for record in records:
                if not self.scorable(record):
                    record["scores"], record["metric_errors"] = {}, {}
                    continue
                record["scores"], record["metric_errors"] = await self._score_record(
                    metrics, record
                )

        asyncio.run(score_all())
        return records
