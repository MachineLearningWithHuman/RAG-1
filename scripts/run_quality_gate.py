
import json
import sys
from pathlib import Path

from app.evaluation.quality_gate import evaluate_quality_gate


def main():
    metrics_path = Path("evaluation_results/metrics.json")

    if not metrics_path.exists():
        print("ERROR: Evaluation metrics file not found.")
        return 2

    with metrics_path.open("r", encoding="utf-8") as file:
        metrics = json.load(file)

    result = evaluate_quality_gate(metrics)

    print("RAG QUALITY GATE")
    print("================")
    print("Passed:", result.passed)

    for name, value in result.metrics.items():
        print(f"{name}: {value}")

    for failure in result.failures:
        print("FAIL:", failure)

    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
