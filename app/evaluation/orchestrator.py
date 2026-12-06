"""End-to-end RAG evaluation run.

    validate dataset -> load samples -> run RAG -> RAGAS scoring
    -> aggregate -> regression check vs baseline -> quality gate
    -> report (runs/<evaluation_id>.json and runs/latest.json)

A run PASSES only when all of these hold:
- the dataset is valid and has at least minimum_sample_count samples;
- no more than max_failed_samples samples failed (a failed RAG call or
  a metric that errored or was not a finite number in [0, 1]);
- every gated metric has a value (fail_on_missing_metrics);
- the quality gate's absolute thresholds pass;
- there is no regression against the baseline (fail_on_regression).
  Without a baseline the run fails, unless save_baseline=True creates
  one from this run (only when everything else passed).

Unanswerable samples are not scored by RAGAS; they count toward
abstention correctness, which the quality gate checks.
"""

import json
import math
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

from app.evaluation.ragas_evaluator import METRIC_NAMES


class EvaluationOrchestrator:

    def __init__(
        self,
        config,
        dataset_loader,
        dataset_validator,
        rag_runner,
        ragas_evaluator,
        regression_detector,
        quality_gate,
        run_metadata: dict | None = None,
    ):
        self.config = config
        self.dataset_loader = dataset_loader
        self.dataset_validator = dataset_validator
        self.rag_runner = rag_runner
        self.ragas_evaluator = ragas_evaluator
        self.regression_detector = regression_detector
        # Callable(metrics) -> object with .passed and .failures
        # (app.evaluation.quality_gate.evaluate_quality_gate).
        self.quality_gate = quality_gate
        # Model names, prompt version, retrieval configuration, ...
        self.run_metadata = run_metadata or {}

    def run(self, *, save_baseline: bool = False, limit: int | None = None) -> dict:
        started = time.perf_counter()
        timestamp = datetime.now(timezone.utc)
        evaluation_id = f"eval-{timestamp:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"

        # 1. Validate dataset.
        validation = self.dataset_validator.validate(
            self.config.dataset_path
        )
        if not validation["valid"]:
            raise ValueError(
                f"Invalid dataset: {validation['errors']}"
            )
        if validation["total_records"] == 0:
            raise ValueError("Invalid dataset: no evaluation samples")

        # 2. Load samples (validated records, in file order).
        samples = self.dataset_loader.load(self.config.dataset_path)
        if limit is not None:
            samples = samples[:limit]

        # 3. Ask the RAG system; 4. score with RAGAS.
        records = self.rag_runner.run(samples)
        records = self.ragas_evaluator.run(records)

        # 5. Aggregate (failures counted, never dropped).
        metrics, failures = aggregate(records)
        sample_count = len(records)

        # 6. Regression check against the baseline.
        baseline = self._load_baseline()
        if baseline is None:
            regression = {"status": "no_baseline"}
        else:
            regression = self.regression_detector.compare(
                baseline=baseline["metrics"],
                candidate=metrics,
                sample_count=sample_count,
            )

        # 7. Quality gate (absolute thresholds).
        gate = self.quality_gate(metrics)
        gate_status = "passed" if gate.passed else "failed"

        # 8. Overall status, with every reason it failed.
        reasons = []
        if sample_count < self.config.minimum_sample_count:
            reasons.append(
                f"insufficient samples: {sample_count} < {self.config.minimum_sample_count}"
            )
        if len(failures) > self.config.max_failed_samples:
            reasons.append(
                f"{len(failures)} failed sample(s) (allowed {self.config.max_failed_samples})"
            )
        missing = [name for name in METRIC_NAMES if metrics.get(name) is None]
        if missing and self.config.fail_on_missing_metrics:
            reasons.append(f"missing metrics: {missing}")
        if not gate.passed:
            reasons.extend(f"quality gate: {failure}" for failure in gate.failures)
        if self.config.fail_on_regression:
            if regression["status"] == "no_baseline" and not save_baseline:
                reasons.append(
                    f"no baseline at {self.config.baseline_path} "
                    "(run with --save-baseline to create one from a passing run)"
                )
            elif regression["status"] not in ("passed", "no_baseline"):
                reasons.append(f"regression check: {regression['status']}")

        status = "failed" if reasons else "passed"

        report = {
            "evaluation_id": evaluation_id,
            "timestamp": timestamp.isoformat(),
            "dataset_path": self.config.dataset_path,
            "dataset_version": self.config.dataset_version,
            "rag_version": self.config.rag_version,
            **self.run_metadata,
            "sample_count": sample_count,
            "answerable_count": sum(1 for r in records if r["expected_answerable"]),
            "failed_sample_count": len(failures),
            "metrics": metrics,
            "regression_status": regression["status"],
            "regression": regression,
            "quality_gate_status": gate_status,
            "quality_gate_failures": list(gate.failures),
            "status": status,
            "reasons": reasons,
            "failures": failures,
            "duration_seconds": round(time.perf_counter() - started, 1),
            "samples": [_sample_report(record) for record in records],
        }

        # A baseline is only ever created from a run that passed.
        if save_baseline and baseline is None and status == "passed":
            self._write(Path(self.config.baseline_path), report)
            report["regression_status"] = "baseline_created"

        self._write_report(report)
        return report

    # Files ------------------------------------------------------------------

    def _load_baseline(self):
        path = Path(self.config.baseline_path)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def _write_report(self, report):
        directory = Path(self.config.report_directory)
        self._write(directory / f"{report['evaluation_id']}.json", report)
        self._write(directory / "latest.json", report)

    @staticmethod
    def _write(path: Path, data: dict):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def aggregate(records) -> tuple[dict, list[dict]]:
    """(metrics, failures).

    RAGAS metrics are means over answerable samples; citation validity
    over samples that gave an answer; abstention correctness over all
    samples; latency_ms is the median and latency_p95_ms the 95th
    percentile end-to-end latency; error_rate is the share of samples
    whose RAG call failed.
    """

    failures = []
    for record in records:
        if record["status"] != "ok":
            failures.append({"id": record["id"], "error": record["error"]})
        for metric, error in (record.get("metric_errors") or {}).items():
            failures.append({"id": record["id"], "error": f"{metric}: {error}"})

    failed_ids = {failure["id"] for failure in failures}
    clean = [r for r in records if r["status"] == "ok"]

    def mean_of(values):
        values = [v for v in values if v is not None]
        return round(mean(values), 4) if values else None

    metrics = {
        name: mean_of(
            r["scores"].get(name)
            for r in clean
            if r["expected_answerable"] and r["id"] not in failed_ids
        )
        for name in METRIC_NAMES
    }
    metrics["citation_validity"] = mean_of(
        float(r["citation_valid"]) for r in clean if r.get("citation_valid") is not None
    )
    metrics["abstention_correctness"] = mean_of(
        float(r["abstention_correct"]) for r in clean
    )
    latencies = [r["latency_ms"] for r in clean if r.get("latency_ms") is not None]
    metrics["latency_ms"] = round(median(latencies), 1) if latencies else None
    metrics["latency_p95_ms"] = round(percentile(latencies, 95), 1) if latencies else None
    # Requests that failed outright (the RAG call raised), over all samples.
    metrics["error_rate"] = (
        round(sum(1 for r in records if r["status"] != "ok") / len(records), 4)
        if records else None
    )

    return metrics, failures


def percentile(values, q: float) -> float:
    """Nearest-rank percentile (q in 0-100) of a non-empty sequence."""

    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def _sample_report(record) -> dict:
    return {
        key: record.get(key)
        for key in (
            "id", "category", "expected_answerable", "status", "error",
            "user_input", "response", "reference", "abstained",
            "abstention_correct", "citation_valid", "latency_ms",
            "scores", "metric_errors", "sources",
        )
    }
