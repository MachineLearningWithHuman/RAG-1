"""Absolute release gate over the evaluation contract.

Checks completeness, sample size, the Phase 22 quality thresholds and
the service-level objectives (p95 latency, error rate). It fails closed:
a missing value is a failure, never a pass.

This is one check of the release policy (app.release.policy), which
also requires the regression check, integrity and security tests.
The thresholds and the minimum sample count of 20 are the illustrative
Phase 22 policy, not certified production values or a statistical
guarantee; a production policy also sets dataset coverage, confidence
and per-category requirements.
"""

import os

from app.evaluation.quality_gate import DEFAULT_THRESHOLDS
from app.observability.evaluation_contract import COMPLETE, RAGEvaluationMetrics

THRESHOLDS = dict(DEFAULT_THRESHOLDS)

MINIMUM_SAMPLE_COUNT = int(os.getenv("RELEASE_MINIMUM_SAMPLE_COUNT", "20"))

# Application SLOs. Set them for your deployment; the defaults suit the
# local llama3.1:8b setup, not a production commitment.
P95_LATENCY_SLO_MS = float(os.getenv("RELEASE_P95_LATENCY_SLO_MS", "30000"))
MAX_ERROR_RATE = float(os.getenv("RELEASE_MAX_ERROR_RATE", "0"))


def evaluate_release(
    metrics: RAGEvaluationMetrics,
    *,
    thresholds: dict | None = None,
    minimum_sample_count: int = MINIMUM_SAMPLE_COUNT,
    p95_latency_slo_ms: float = P95_LATENCY_SLO_MS,
    max_error_rate: float = MAX_ERROR_RATE,
) -> dict:
    failures = []

    if metrics.evaluation_status != COMPLETE:
        failures.append(
            f"evaluation incomplete ({metrics.failed_sample_count} failed sample(s) "
            "or missing metrics)"
        )
    if metrics.sample_count < minimum_sample_count:
        failures.append(
            f"insufficient evaluation samples: {metrics.sample_count} < {minimum_sample_count}"
        )

    for name, threshold in (thresholds or THRESHOLDS).items():
        value = getattr(metrics, name)
        if value is None:
            failures.append(f"missing metric: {name}")
        elif not 0 <= value <= 1:
            failures.append(f"invalid metric: {name}={value}")
        elif value < threshold:
            failures.append(f"threshold failure: {name} {value:.3f} < {threshold:.3f}")

    if metrics.latency_p95_ms is None:
        failures.append("missing metric: latency_p95_ms")
    elif metrics.latency_p95_ms > p95_latency_slo_ms:
        failures.append(
            f"SLO failure: p95 latency {metrics.latency_p95_ms:.0f} ms > {p95_latency_slo_ms:.0f} ms"
        )
    if metrics.error_rate is None:
        failures.append("missing metric: error_rate")
    elif metrics.error_rate > max_error_rate:
        failures.append(f"SLO failure: error rate {metrics.error_rate:.3f} > {max_error_rate:.3f}")

    return {
        "approved": len(failures) == 0,
        "failures": failures,
        "thresholds": dict(thresholds or THRESHOLDS),
        "slo": {"p95_latency_ms": p95_latency_slo_ms, "max_error_rate": max_error_rate},
        "minimum_sample_count": minimum_sample_count,
    }
