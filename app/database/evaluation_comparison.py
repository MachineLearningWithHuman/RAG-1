
from sqlalchemy import select, desc

from app.database.connection import SessionLocal
from app.database.evaluation_models import RAGEvaluationRun
from app.evaluation.regression_detector import (
    compare_evaluation_runs,
)


METRICS = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "citation_validity",
    "abstention_correctness",
]


def compare_latest_runs():

    db = SessionLocal()

    try:
        runs = db.scalars(
            select(RAGEvaluationRun)
            .order_by(desc(RAGEvaluationRun.created_at))
            .limit(2)
        ).all()

        if len(runs) < 2:
            return {
                "status": "insufficient_data",
                "message": "At least two evaluation runs are required.",
            }

        candidate = runs[0]
        baseline = runs[1]

        # Avoid comparing unrelated evaluation datasets.
        if baseline.dataset_version != candidate.dataset_version:
            return {
                "status": "incompatible_datasets",
                "message": (
                    "The latest runs use different dataset versions. "
                    "Compare only runs evaluated on the same dataset."
                ),
                "baseline_run_id": baseline.id,
                "candidate_run_id": candidate.id,
            }

        baseline_metrics = {
            metric: getattr(baseline, metric)
            for metric in METRICS
        }

        candidate_metrics = {
            metric: getattr(candidate, metric)
            for metric in METRICS
        }

        report = compare_evaluation_runs(
            baseline_metrics,
            candidate_metrics,
        )

        return {
            "status": "compared",
            "baseline_run_id": baseline.id,
            "candidate_run_id": candidate.id,
            "baseline_model": baseline.model_name,
            "candidate_model": candidate.model_name,
            "dataset_version": candidate.dataset_version,
            "has_regression": report.has_regression,
            "comparisons": report.comparisons,
            "regressions": report.regressions,
        }

    finally:
        db.close()
