
import json
from pathlib import Path


REQUIRED_FIELDS = {
    "id",
    "question",
    "ground_truth",
    "reference_contexts",
    "expected_answerable",
    "category",
    "difficulty",
    "dataset_version",
}


class DatasetValidator:

    def validate(self, file_path):

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(path)

        records = []
        errors = []
        seen_ids = set()

        with path.open(
            "r",
            encoding="utf-8"
        ) as file:

            for line_number, line in enumerate(file, 1):

                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    errors.append(
                        f"Line {line_number}: invalid JSON: {exc}"
                    )
                    continue

                missing = REQUIRED_FIELDS - record.keys()

                if missing:
                    errors.append(
                        f"Line {line_number}: missing {missing}"
                    )
                    continue

                case_id = record["id"]

                if case_id in seen_ids:
                    errors.append(
                        f"Line {line_number}: duplicate ID {case_id}"
                    )
                    continue

                seen_ids.add(case_id)

                if not isinstance(record["question"], str) or not record["question"].strip():
                    errors.append(
                        f"Line {line_number}: empty question"
                    )

                if not isinstance(record["reference_contexts"], list):
                    errors.append(
                        f"Line {line_number}: reference_contexts must be a list"
                    )

                if not isinstance(record["expected_answerable"], bool):
                    errors.append(
                        f"Line {line_number}: expected_answerable must be boolean"
                    )

                if (
                    record["expected_answerable"]
                    and not record["reference_contexts"]
                ):
                    errors.append(
                        f"Line {line_number}: answerable case needs reference evidence"
                    )

                if (
                    not record["expected_answerable"]
                    and record["reference_contexts"]
                ):
                    errors.append(
                        f"Line {line_number}: unanswerable case should not have reference evidence"
                    )

                records.append(record)

        return {
            "valid": len(errors) == 0,
            "records": records,
            "errors": errors,
            "total_records": len(records),
        }
