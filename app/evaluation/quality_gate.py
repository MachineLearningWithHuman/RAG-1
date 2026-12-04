
from dataclasses import dataclass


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
