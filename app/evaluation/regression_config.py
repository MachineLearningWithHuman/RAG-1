
from dataclasses import dataclass


@dataclass(frozen=True)
class RegressionPolicy:

    metric_directions = {
        "faithfulness": "higher",
        "answer_relevancy": "higher",
        "context_precision": "higher",
        "context_recall": "higher",
        "citation_validity": "higher",
        "abstention_correctness": "higher",
        "latency_ms": "lower",
    }

    allowed_drops = {
        "faithfulness": 0.05,
        "answer_relevancy": 0.05,
        "context_precision": 0.05,
        "context_recall": 0.05,
        # Any drop in citation validity or abstention is a regression.
        "citation_validity": 0.0,
        "abstention_correctness": 0.0,
        "latency_ms": 100,
    }

    # A dataclass field, so callers can align it with their run
    # configuration: RegressionPolicy(minimum_sample_count=...).
    minimum_sample_count: int = 20
