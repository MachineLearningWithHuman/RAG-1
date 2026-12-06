"""Configuration of one end-to-end evaluation run.

Defaults below; each value can be overridden by an EVAL_* environment
variable (from_env), so CI and deployments configure runs without code
changes.
"""

import os
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class EvaluationConfig:
    dataset_path: str = (
        "data/evaluation/golden_dataset.jsonl"
    )
    baseline_path: str = (
        "reports/evaluation/baselines/rag_v1_0.json"
    )
    report_directory: str = (
        "reports/evaluation/runs"
    )
    minimum_sample_count: int = 20
    fail_on_regression: bool = True
    fail_on_missing_metrics: bool = True
    # A sample whose RAG call or metric scoring failed is a failure of
    # the run, never silently dropped from the averages.
    max_failed_samples: int = 0
    dataset_version: str = "2.0"
    rag_version: str = "1.0"
    # Chunks given to the generator for each question.
    top_k: int = 3

    @classmethod
    def from_env(cls, **overrides) -> "EvaluationConfig":
        """Defaults, then EVAL_<FIELD> environment variables, then
        explicit overrides (e.g. from command-line arguments)."""

        values = {}
        for field in fields(cls):
            raw = os.getenv(f"EVAL_{field.name.upper()}")
            if raw is None or raw.strip() == "":
                continue
            if field.type in (bool, "bool"):
                values[field.name] = raw.strip().lower() in ("1", "true", "yes", "on")
            elif field.type in (int, "int"):
                values[field.name] = int(raw)
            else:
                values[field.name] = raw.strip()

        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)
