"""Compare RAG experiment results: a model-selection scorecard.

compare_experiments() compares two metric dictionaries: difference and
absolute threshold per metric. It is not a regression detector or a
release gate.

compare_evaluation_reports() compares two evaluation reports written by
scripts.run_evaluation and adds what a fair comparison needs:
- both runs must use the same evaluation dataset (same SHA-256),
  otherwise differences cannot be attributed to the configuration;
- the configuration changes between the runs are listed, with a warning
  when more than one major variable changed;
- regression per metric under the Phase 22 tolerance
  (delta < -tolerance);
- statistical uncertainty: a paired bootstrap 95% confidence interval
  of the difference over the samples both runs share. A difference
  whose interval contains zero, or one measured on fewer than
  minimum_sample_count samples, is reported as inconclusive rather
  than as an improvement or decline;
- service level: p95 latency and error rate.
"""

import random
from typing import Any

from app.evaluation.quality_gate import DEFAULT_THRESHOLDS
from app.evaluation.regression_config import RegressionPolicy

QUALITY_THRESHOLDS = dict(DEFAULT_THRESHOLDS)

# Per-sample value of each metric in a report's samples.
_SAMPLE_VALUE = {
    "faithfulness": lambda s: (s.get("scores") or {}).get("faithfulness"),
    "answer_relevancy": lambda s: (s.get("scores") or {}).get("answer_relevancy"),
    "context_precision": lambda s: (s.get("scores") or {}).get("context_precision"),
    "context_recall": lambda s: (s.get("scores") or {}).get("context_recall"),
    "citation_validity": lambda s: _as_float(s.get("citation_valid")),
    "abstention_correctness": lambda s: _as_float(s.get("abstention_correct")),
}

# Configuration that counts as one "major variable" of an experiment.
MAJOR_VARIABLES = (
    "llm", "llm_digest", "prompt_sha256", "embedding", "embedding_digest",
    "reranker", "reranker_revision", "retrieval_config", "top_k",
    "judge", "judge_digest", "judge_config",
)


def _as_float(value):
    return None if value is None else float(value)


def compare_experiments(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> dict:
    results = {}

    for metric, threshold in QUALITY_THRESHOLDS.items():
        old = baseline.get(metric)
        new = candidate.get(metric)

        if old is None or new is None:
            results[metric] = {
                "status": "incomplete",
                "baseline": old,
                "candidate": new,
            }
            continue

        delta = new - old
        results[metric] = {
            "baseline": old,
            "candidate": new,
            "delta": round(delta, 4),
            "threshold": threshold,
            "passes_absolute_threshold": new >= threshold,
        }

    return results


def paired_bootstrap_interval(
    pairs: list[tuple[float, float]],
    *,
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float] | None:
    """Confidence interval of mean(candidate - baseline) over paired samples."""

    if len(pairs) < 2:
        return None
    differences = [new - old for old, new in pairs]
    rng = random.Random(seed)
    n = len(differences)
    means = sorted(
        sum(rng.choice(differences) for _ in range(n)) / n
        for _ in range(resamples)
    )
    tail = (1 - confidence) / 2
    low = means[int(tail * resamples)]
    high = means[min(resamples - 1, int((1 - tail) * resamples))]
    return round(low, 4), round(high, 4)


def configuration_changes(baseline_report: dict, candidate_report: dict) -> list[str]:
    old = baseline_report.get("reproducibility") or {}
    new = candidate_report.get("reproducibility") or {}
    return [key for key in MAJOR_VARIABLES if old.get(key) != new.get(key)]


def compare_evaluation_reports(
    baseline_report: dict,
    candidate_report: dict,
    *,
    policy: RegressionPolicy | None = None,
    minimum_sample_count: int | None = None,
) -> dict:
    policy = policy or RegressionPolicy()
    minimum = minimum_sample_count or policy.minimum_sample_count

    baseline_dataset = (baseline_report.get("reproducibility") or {}).get("dataset_sha256")
    candidate_dataset = (candidate_report.get("reproducibility") or {}).get("dataset_sha256")
    if not baseline_dataset or baseline_dataset != candidate_dataset:
        return {
            "comparable": False,
            "reason": "the runs did not use the same evaluation dataset (SHA-256 differs "
                      "or is not recorded); differences cannot be attributed to the "
                      "configuration",
        }

    changes = configuration_changes(baseline_report, candidate_report)
    warnings = []
    if len(changes) > 1:
        warnings.append(
            f"{len(changes)} major variables changed ({', '.join(changes)}); "
            "change one at a time to attribute the difference"
        )

    base_samples = {s["id"]: s for s in baseline_report.get("samples", [])}
    new_samples = {s["id"]: s for s in candidate_report.get("samples", [])}
    shared = sorted(base_samples.keys() & new_samples.keys())

    old_metrics = baseline_report.get("metrics") or {}
    new_metrics = candidate_report.get("metrics") or {}

    metrics = {}
    for metric, threshold in QUALITY_THRESHOLDS.items():
        old, new = old_metrics.get(metric), new_metrics.get(metric)
        if old is None or new is None:
            metrics[metric] = {"status": "incomplete", "baseline": old, "candidate": new}
            continue

        delta = round(new - old, 4)
        tolerance = policy.allowed_drops.get(metric, 0.0)
        pairs = [
            (a, b)
            for a, b in (
                (_SAMPLE_VALUE[metric](base_samples[i]), _SAMPLE_VALUE[metric](new_samples[i]))
                for i in shared
            )
            if a is not None and b is not None
        ]
        interval = paired_bootstrap_interval(pairs)

        if delta < -tolerance:
            status = "regression"
        elif len(pairs) < minimum or interval is None:
            status = "insufficient_samples"
        elif interval[0] > 0:
            status = "improved"
        elif interval[1] < 0:
            status = "declined_within_tolerance"
        else:
            status = "no_significant_difference"

        metrics[metric] = {
            "baseline": old,
            "candidate": new,
            "delta": delta,
            "tolerance": tolerance,
            "threshold": threshold,
            "passes_absolute_threshold": new >= threshold,
            "paired_samples": len(pairs),
            "ci95": interval,
            "status": status,
        }

    service = {
        name: {
            "baseline": old_metrics.get(name),
            "candidate": new_metrics.get(name),
        }
        for name in ("latency_ms", "latency_p95_ms", "error_rate")
    }

    return {
        "comparable": True,
        "configuration_changes": changes,
        "warnings": warnings,
        "shared_samples": len(shared),
        "metrics": metrics,
        "service_level": service,
        "regressions": [m for m, r in metrics.items() if r.get("status") == "regression"],
        "incomplete": [m for m, r in metrics.items() if r.get("status") == "incomplete"],
    }
