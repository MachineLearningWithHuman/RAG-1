
import json

from pathlib import Path


class EvaluationDatasetLoader:
    """Load evaluation samples from a JSON list (.json) or JSON Lines
    (.jsonl, one record per line) file."""

    REQUIRED = (
        "question",
        "ground_truth",
        "reference_contexts",
    )

    def load(self, file_path):

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(path)

        with path.open(
            "r",
            encoding="utf-8"
        ) as file:

            if path.suffix.lower() == ".jsonl":
                records = [
                    json.loads(line)
                    for line in file
                    if line.strip()
                ]
            else:
                records = json.load(file)

        if not isinstance(records, list):
            raise ValueError(
                "Evaluation dataset must be a JSON list"
            )

        for index, record in enumerate(records):

            for field in self.REQUIRED:
                if field not in record:
                    raise ValueError(
                        f"Missing {field} in record {index}"
                    )

        return records
