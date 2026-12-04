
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
