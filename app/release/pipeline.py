"""Controlled promotion: evaluation evidence -> release decision.

    development candidate (prompt / model / retrieval change)
      -> evaluation (scripts.run_evaluation, RAGAS, same golden dataset)
      -> evaluation contract (app.observability.evaluation_contract)
      -> comparison with the baseline (regression + uncertainty)
      -> security tests
      -> MLflow experiment (params, artifacts, metrics, run ID)
      -> release decision (quality, regression, integrity, security)
      -> decision recorded on the MLflow run; approved -> production
         manifest, rejected -> nothing is promoted

The pipeline fails closed: missing evaluation results, metrics,
identifiers or security results reject the release.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

from app.evaluation.orchestrator_config import EvaluationConfig
from app.evaluation.regression_config import RegressionPolicy
from app.observability.evaluation_contract import RAGEvaluationMetrics
from app.observability.experiment_comparison import compare_evaluation_reports
from app.observability.experiment_tracker import log_release_experiment, record_promotion
from app.release.manifest import (
    RELEASE_CONFIG_PATH,
    check_integrity,
    load_declared_manifest,
    qdrant_dense_dimension,
    reproducibility_snapshot,
    resolve_manifest,
)
from app.release.policy import decide_release, run_security_tests

DEFAULT_REPORT = Path("reports/evaluation/runs/latest.json")
RELEASE_DIRECTORY = Path("reports/releases")
# The approved manifest of the production release.
PRODUCTION_MANIFEST = RELEASE_DIRECTORY / "production.json"

# Per-sample fields safe to log: scores and flags, no questions,
# answers or retrieved document text.
SAMPLE_FIELDS = ("id", "category", "status", "error", "abstained",
                 "abstention_correct", "citation_valid", "latency_ms",
                 "scores", "metric_errors")


class ReleaseRejected(RuntimeError):
    def __init__(self, result: dict):
        super().__init__("RAG release rejected")
        self.result = result


def evaluation_summary(report: dict) -> dict:
    summary = {
        key: report.get(key)
        for key in ("evaluation_id", "timestamp", "dataset_version", "status",
                    "reasons", "sample_count", "answerable_count",
                    "failed_sample_count", "failures", "metrics", "regression",
                    "quality_gate_status", "quality_gate_failures")
    }
    summary["samples"] = [
        {key: sample.get(key) for key in SAMPLE_FIELDS}
        for sample in report.get("samples", [])
    ]
    return summary


def _load_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def approved_release_exists(directory: Path = RELEASE_DIRECTORY) -> bool:
    return PRODUCTION_MANIFEST.exists() if directory == RELEASE_DIRECTORY \
        else (directory / "production.json").exists()


def execute_release_pipeline(
    *,
    report_path: Path = DEFAULT_REPORT,
    manifest_path: Path = RELEASE_CONFIG_PATH,
    run_evaluation: bool = False,
    save_baseline: bool = False,
    run_security: bool = True,
) -> dict:
    """Run the release pipeline; return the result or raise ReleaseRejected."""

    # 1. The RAG evaluation (or the report it wrote).
    if run_evaluation:
        from scripts.run_evaluation import run_rag_evaluation

        report, _ = run_rag_evaluation(save_baseline=save_baseline)
    else:
        report = _load_json(Path(report_path))
        if report is None:
            raise FileNotFoundError(
                f"No evaluation report at {report_path}. "
                "Run python -m scripts.run_evaluation first."
            )

    # 2. Validate it against the evaluation contract (raises if malformed).
    RAGEvaluationMetrics.from_report(report)

    # 3. Compare against the baseline (regression + uncertainty).
    config = EvaluationConfig.from_env()
    baseline = _load_json(Path(config.baseline_path))
    comparison = None
    if baseline is not None and baseline.get("evaluation_id") != report.get("evaluation_id"):
        comparison = compare_evaluation_reports(
            baseline, report,
            policy=RegressionPolicy(minimum_sample_count=config.minimum_sample_count),
        )

    # Integrity: declared manifest, report and running system agree.
    declared = load_declared_manifest(manifest_path)
    recorded = report.get("reproducibility") or {}
    snapshot = reproducibility_snapshot(
        dataset_path=report["dataset_path"],
        top_k=recorded.get("top_k", report.get("top_k")),
    )
    qdrant = qdrant_dense_dimension()
    manifest = resolve_manifest(declared, snapshot, report, qdrant)
    integrity_failures = check_integrity(declared, snapshot, report, qdrant)

    # 4. Security and integration checks.
    security = run_security_tests() if run_security else None

    # 5. Record the experiment.
    run_id = log_release_experiment(
        manifest, report.get("metrics") or {},
        evaluation_summary=evaluation_summary(report), comparison=comparison,
    )

    # 6. Decide.
    decision = decide_release(
        report, integrity_failures, security,
        comparison=comparison, first_release=not approved_release_exists(),
    ).to_dict()

    # 7. Record the decision on the run, and locally.
    reason = (
        "all required quality, regression, integrity and security gates passed"
        if decision["approved"] else "; ".join(decision["reasons"])
    )
    record_promotion(run_id, decision["approved"], reason, decision)

    manifest["mlflow_run_id"] = run_id
    record = {
        "release_id": manifest["release_id"],
        "decided_at": datetime.now(timezone.utc).isoformat(),
        "approved": decision["approved"],
        "mlflow_run_id": run_id,
        "evaluation_id": report.get("evaluation_id"),
        "decision": decision,
        "manifest": manifest,
    }
    path = RELEASE_DIRECTORY / manifest["release_id"] / f"{report['evaluation_id']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    result = {
        "release_id": manifest["release_id"],
        "approved": decision["approved"],
        "status": "approved" if decision["approved"] else "rejected",
        "checks": {name: check["passed"] for name, check in decision["checks"].items()},
        "reasons": decision["reasons"],
        "mlflow_run_id": run_id,
        "release_record": str(path),
    }

    if not decision["approved"]:
        raise ReleaseRejected(result)

    # Promotion: the approved manifest becomes the production manifest.
    PRODUCTION_MANIFEST.write_text(json.dumps(record, indent=2), encoding="utf-8")
    result["production_manifest"] = str(PRODUCTION_MANIFEST)
    return result
