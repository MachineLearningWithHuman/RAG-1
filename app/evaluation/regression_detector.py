
from dataclasses import dataclass


METRIC_TOLERANCES = {
    "faithfulness": 0.05,
    "answer_relevancy": 0.05,
    "context_precision": 0.05,
    "context_recall": 0.05,
    "citation_validity": 0.00,
    "abstention_correctness": 0.00,
}


@dataclass
class RegressionReport:
    has_regression: bool
    comparisons: dict
    regressions: list[str]


def compare_evaluation_runs(
    baseline: dict,
    candidate: dict,
) -> RegressionReport:

    comparisons = {}
    regressions = []

    for metric, tolerance in METRIC_TOLERANCES.items():

        old_value = baseline.get(metric)
        new_value = candidate.get(metric)

        if old_value is None or new_value is None:
            comparisons[metric] = {
                "baseline": old_value,
                "candidate": new_value,
                "delta": None,
                "status": "not_comparable",
            }
            continue

        delta = round(new_value - old_value, 4)

        if delta < -tolerance:
            status = "regression"
            regressions.append(
                f"{metric}: decreased by {abs(delta):.4f}"
            )
        elif delta > tolerance:
            status = "improved"
        else:
            status = "stable"

        comparisons[metric] = {
            "baseline": old_value,
            "candidate": new_value,
            "delta": delta,
            "status": status,
        }

    return RegressionReport(
        has_regression=bool(regressions),
        comparisons=comparisons,
        regressions=regressions,
    )




class RegressionDetector:

    def __init__(self, policy):
        self.policy = policy

    def compare(
        self,
        baseline,
        candidate,
        sample_count,
    ):

        results = {}

        if sample_count < self.policy.minimum_sample_count:
            return {
                "status": "insufficient_data",
                "sample_count": sample_count,
                "minimum_required": (
                    self.policy.minimum_sample_count
                ),
                "metrics": {},
            }

        for metric, direction in (
            self.policy.metric_directions.items()
        ):

            if (
                metric not in baseline
                or metric not in candidate
                or baseline[metric] is None
                or candidate[metric] is None
            ):
                results[metric] = {
                    "status": "missing_metric"
                }
                continue

            base = float(baseline[metric])
            current = float(candidate[metric])

            delta = current - base

            if direction == "higher":
                regression = (
                    delta < -self.policy.allowed_drops[metric]
                )
            else:
                regression = (
                    delta > self.policy.allowed_drops[metric]
                )

            results[metric] = {
                "baseline": base,
                "candidate": current,
                "delta": round(delta, 4),
                "status": (
                    "regression" if regression else "passed"
                ),
            }

        has_regression = any(
            result.get("status") == "regression"
            for result in results.values()
        )

        has_missing = any(
            result.get("status") == "missing_metric"
            for result in results.values()
        )

        if has_regression or has_missing:
            status = "failed"
        else:
            status = "passed"

        return {
            "status": status,
            "sample_count": sample_count,
            "metrics": results,
        }