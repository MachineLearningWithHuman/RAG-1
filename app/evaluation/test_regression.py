
from app.evaluation.regression_config import (
    RegressionPolicy
)

from app.evaluation.regression_detector import (
    RegressionDetector
)


baseline = {
    "faithfulness": 0.94,
    "answer_relevancy": 0.91,
    "context_precision": 0.89,
    "context_recall": 0.92,
    "latency_ms": 850,
}

candidate = {
    "faithfulness": 0.82,
    "answer_relevancy": 0.90,
    "context_precision": 0.75,
    "context_recall": 0.93,
    "latency_ms": 780,
}

detector = RegressionDetector(
    RegressionPolicy()
)

report = detector.compare(
    baseline=baseline,
    candidate=candidate,
    sample_count=100,
)

print(report)

assert report["status"] == "failed"
assert report["metrics"]["faithfulness"]["status"] == "regression"
assert report["metrics"]["context_precision"]["status"] == "regression"
