"""The evaluation result contract shared by the evaluation pipeline,
the release gate and the MLflow logger.

A missing metric stays None: it is never replaced with 0 or 1, and an
incomplete evaluation is never treated as successful.
"""

from typing import Optional

from pydantic import BaseModel, Field

COMPLETE = "complete"
INCOMPLETE = "incomplete"

QUALITY_METRICS = (
    "faithfulness", "answer_relevancy", "context_precision", "context_recall",
    "citation_validity", "abstention_correctness",
)


class RAGEvaluationMetrics(BaseModel):
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    context_precision: Optional[float] = None
    context_recall: Optional[float] = None
    citation_validity: Optional[float] = None
    abstention_correctness: Optional[float] = None
    # Service level: 95th percentile latency and share of failed requests.
    latency_p95_ms: Optional[float] = Field(default=None, ge=0)
    error_rate: Optional[float] = Field(default=None, ge=0, le=1)
    sample_count: int = Field(ge=0)
    failed_sample_count: int = Field(default=0, ge=0)
    dataset_version: str
    dataset_sha256: Optional[str] = None
    evaluation_id: Optional[str] = None
    evaluation_status: str

    @classmethod
    def from_report(cls, report: dict) -> "RAGEvaluationMetrics":
        """Build from a report written by scripts.run_evaluation.

        The evaluation is complete only when every sample ran and was
        scored (no failed samples) and every quality metric has a value.
        """

        metrics = report.get("metrics") or {}
        failed = report.get("failed_sample_count")
        complete = (
            failed == 0
            and report.get("sample_count", 0) > 0
            and all(metrics.get(name) is not None for name in QUALITY_METRICS)
        )
        return cls(
            **{name: metrics.get(name) for name in QUALITY_METRICS},
            latency_p95_ms=metrics.get("latency_p95_ms"),
            error_rate=metrics.get("error_rate"),
            sample_count=report.get("sample_count") or 0,
            failed_sample_count=failed or 0,
            dataset_version=str(report.get("dataset_version") or ""),
            dataset_sha256=(report.get("reproducibility") or {}).get("dataset_sha256"),
            evaluation_id=report.get("evaluation_id"),
            evaluation_status=COMPLETE if complete else INCOMPLETE,
        )
