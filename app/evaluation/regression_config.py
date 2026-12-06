
from dataclasses import dataclass


@dataclass(frozen=True)
class RegressionPolicy:

    metric_directions = {
        "faithfulness": "higher",
        "answer_relevancy": "higher",
        "context_precision": "higher",
        "context_recall": "higher",
        "latency_ms": "lower",
    }

    allowed_drops = {
        "faithfulness": 0.05,
        "answer_relevancy": 0.05,
        "context_precision": 0.05,
        "context_recall": 0.05,
        "latency_ms": 100,
    }

    minimum_sample_count = 20
