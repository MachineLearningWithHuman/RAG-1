
import json

from pathlib import Path


class EvaluationDatasetLoader:

    def load(self, file_path):

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(path)

        with path.open(
            "r",
            encoding="utf-8"
        ) as file:

            records = json.load(file)

        if not isinstance(records, list):
            raise ValueError(
                "Evaluation dataset must be a JSON list"
            )

        for index, record in enumerate(records):

            required = [
                "question",
                "ground_truth",
                "reference_contexts",
            ]

            for field in required:
                if field not in record:
                    raise ValueError(
                        f"Missing {field} in record {index}"
                    )

        return records
