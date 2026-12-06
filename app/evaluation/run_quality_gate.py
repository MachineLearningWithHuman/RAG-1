
import json
import sys

from pathlib import Path

from app.evaluation.quality_gate import (
    RAGQualityGate,
)


BASELINE_PATH = Path(
    "reports/evaluation/baselines/rag_v1_0.json"
)

CANDIDATE_PATH = Path(
    "reports/evaluation/runs/latest.json"
)

REPORT_PATH = Path(
    "reports/evaluation/quality_gate/latest.json"
)


def load_json(path):

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)


def main():

    baseline = load_json(BASELINE_PATH)
    candidate = load_json(CANDIDATE_PATH)

    gate = RAGQualityGate()

    result = gate.evaluate(
        candidate=candidate["metrics"],
        baseline=baseline["metrics"],
        sample_count=candidate["sample_count"],
    )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(result, indent=2))

    if not result["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
