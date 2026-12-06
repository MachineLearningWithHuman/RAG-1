
from dataclasses import dataclass


from app.evaluation.quality_gate_config import (
    QUALITY_THRESHOLDS,
    MAX_ALLOWED_REGRESSION,
    MINIMUM_SAMPLE_COUNT,
)


DEFAULT_THRESHOLDS = {
    "faithfulness": 0.85,
    "answer_relevancy": 0.80,
    "context_precision": 0.80,
    "context_recall": 0.80,
    "citation_validity": 1.00,
    "abstention_correctness": 1.00,
}


@dataclass
class QualityGateResult:
    passed: bool
    metrics: dict
    thresholds: dict
    failures: list[str]


def evaluate_quality_gate(
    metrics: dict,
    thresholds: dict | None = None,
) -> QualityGateResult:

    thresholds = thresholds or DEFAULT_THRESHOLDS
    failures = []

    for metric_name, minimum in thresholds.items():

        value = metrics.get(metric_name)

        if value is None:
            failures.append(
                f"{metric_name}: missing evaluation result"
            )
            continue

        if not isinstance(value, (int, float)):
            failures.append(
                f"{metric_name}: invalid metric value"
            )
            continue

        if not 0.0 <= value <= 1.0:
            failures.append(
                f"{metric_name}: value outside [0, 1]"
            )
            continue

        if value < minimum:
            failures.append(
                f"{metric_name}: {value:.3f} < {minimum:.3f}"
            )

    return QualityGateResult(
        passed=len(failures) == 0,
        metrics=metrics,
        thresholds=thresholds,
        failures=failures,
    )



class RAGQualityGate:

    def evaluate(
        self,
        candidate,
        baseline,
        sample_count,
    ):

        if sample_count < MINIMUM_SAMPLE_COUNT:
            return {
                "status": "insufficient_data",
                "passed": False,
                "reason": "Evaluation dataset is too small",
            }

        metric_results = {}

        for metric, threshold in QUALITY_THRESHOLDS.items():

            current = candidate.get(metric)
            previous = baseline.get(metric)

            if current is None or previous is None:
                metric_results[metric] = {
                    "status": "missing_metric",
                    "passed": False,
                }
                continue

            absolute_pass = current >= threshold

            regression = previous - current

            regression_pass = (
                regression <= MAX_ALLOWED_REGRESSION[metric]
            )

            metric_results[metric] = {
                "candidate": current,
                "baseline": previous,
                "minimum_threshold": threshold,
                "regression": round(regression, 4),
                "absolute_pass": absolute_pass,
                "regression_pass": regression_pass,
                "passed": absolute_pass and regression_pass,
            }

        passed = all(
            result["passed"]
            for result in metric_results.values()
        )

        return {
            "status": "passed" if passed else "failed",
            "passed": passed,
            "sample_count": sample_count,
            "metrics": metric_results,
        }
