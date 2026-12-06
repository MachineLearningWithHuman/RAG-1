"""Experiment comparison scorecard and the evaluation contract / gate."""

import pytest
from pydantic import ValidationError

from app.observability.evaluation_contract import RAGEvaluationMetrics
from app.observability.experiment_comparison import (
    compare_evaluation_reports,
    compare_experiments,
    paired_bootstrap_interval,
)
from app.observability.release_gate import evaluate_release

BASE = {
    "faithfulness": 0.86, "answer_relevancy": 0.84, "context_precision": 0.88,
    "context_recall": 0.90, "citation_validity": 1.00, "abstention_correctness": 1.00,
}


def report(metric_values: dict, per_sample: dict, n: int, *, dataset="d" * 64, **snapshot):
    """A report whose samples all score per_sample[metric] (or a list)."""

    samples = []
    for i in range(n):
        scores = {
            m: (v[i] if isinstance(v, list) else v)
            for m, v in per_sample.items()
            if m in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
        }
        samples.append({"id": f"Q{i}", "scores": scores, "citation_valid": True,
                        "abstention_correct": True})
    return {
        "evaluation_id": "eval",
        "metrics": {**metric_values, "latency_p95_ms": 5000.0, "error_rate": 0.0},
        "samples": samples,
        "reproducibility": {"dataset_sha256": dataset, "prompt_sha256": "p1",
                            "llm": "llama3.1:8b", **snapshot},
    }


# compare_experiments ------------------------------------------------------

def test_compare_experiments_reports_delta_and_threshold():
    candidate = {**BASE, "faithfulness": 0.93, "answer_relevancy": 0.79}

    result = compare_experiments(BASE, candidate)

    assert result["faithfulness"]["delta"] == 0.07
    assert result["faithfulness"]["passes_absolute_threshold"] is True
    assert result["answer_relevancy"]["passes_absolute_threshold"] is False


def test_missing_metric_is_incomplete_not_zero():
    result = compare_experiments(BASE, {**BASE, "context_recall": None})

    assert result["context_recall"] == {"status": "incomplete", "baseline": 0.90, "candidate": None}


# compare_evaluation_reports -----------------------------------------------

def test_runs_on_different_datasets_are_not_comparable():
    a = report(BASE, BASE, 25)
    b = report(BASE, BASE, 25, dataset="e" * 64)

    result = compare_evaluation_reports(a, b)

    assert result["comparable"] is False
    assert "same evaluation dataset" in result["reason"]


def test_regression_beyond_tolerance_is_flagged():
    a = report({**BASE, "faithfulness": 0.92}, {"faithfulness": 0.92}, 25)
    b = report({**BASE, "faithfulness": 0.84}, {"faithfulness": 0.84}, 25)

    result = compare_evaluation_reports(a, b)

    assert result["metrics"]["faithfulness"]["delta"] == -0.08
    assert result["metrics"]["faithfulness"]["status"] == "regression"
    assert result["regressions"] == ["faithfulness"]


def test_small_samples_are_inconclusive():
    a = report({**BASE, "faithfulness": 0.80}, {"faithfulness": 0.80}, 4)
    b = report({**BASE, "faithfulness": 0.95}, {"faithfulness": 0.95}, 4)

    result = compare_evaluation_reports(a, b)

    assert result["metrics"]["faithfulness"]["status"] == "insufficient_samples"


def test_consistent_improvement_is_significant():
    a = report({**BASE, "faithfulness": 0.80}, {"faithfulness": 0.80}, 25)
    b = report({**BASE, "faithfulness": 0.90}, {"faithfulness": [0.88, 0.92] * 12 + [0.90]}, 25)

    row = compare_evaluation_reports(a, b)["metrics"]["faithfulness"]

    assert row["status"] == "improved"
    assert row["ci95"][0] > 0


def test_noisy_difference_is_not_significant():
    noisy = [0.6, 1.0] * 12 + [0.8]
    a = report({**BASE, "faithfulness": 0.80}, {"faithfulness": 0.80}, 25)
    b = report({**BASE, "faithfulness": 0.81}, {"faithfulness": noisy}, 25)

    assert compare_evaluation_reports(a, b)["metrics"]["faithfulness"]["status"] == "no_significant_difference"


def test_changing_several_variables_is_warned_about():
    a = report(BASE, BASE, 25)
    b = report(BASE, BASE, 25, prompt_sha256="p2", llm="qwen3:8b")

    result = compare_evaluation_reports(a, b)

    assert set(result["configuration_changes"]) == {"prompt_sha256", "llm"}
    assert result["warnings"]


def test_bootstrap_needs_two_pairs():
    assert paired_bootstrap_interval([(0.5, 0.6)]) is None
    low, high = paired_bootstrap_interval([(0.5, 0.6)] * 10)
    assert low == high == 0.1


# Contract and gate -------------------------------------------------------

def contract(**changes):
    values = {**BASE, "latency_p95_ms": 5000.0, "error_rate": 0.0, "sample_count": 25,
              "dataset_version": "1.0", "evaluation_status": "complete"}
    values.update(changes)
    return RAGEvaluationMetrics(**values)


def test_gate_approves_a_complete_passing_evaluation():
    assert evaluate_release(contract()) ["approved"] is True


@pytest.mark.parametrize("changes, failure", [
    ({"evaluation_status": "incomplete"}, "evaluation incomplete"),
    ({"sample_count": 19}, "insufficient evaluation samples"),
    ({"faithfulness": None}, "missing metric: faithfulness"),
    ({"citation_validity": 0.99}, "threshold failure: citation_validity"),
    ({"latency_p95_ms": None}, "missing metric: latency_p95_ms"),
])
def test_gate_fails_closed(changes, failure):
    decision = evaluate_release(contract(**changes))

    assert decision["approved"] is False
    assert any(f.startswith(failure) for f in decision["failures"]), decision["failures"]


def test_contract_rejects_impossible_values():
    with pytest.raises(ValidationError):
        contract(sample_count=-1)
    with pytest.raises(ValidationError):
        contract(error_rate=1.5)


def test_contract_from_report_marks_failed_samples_incomplete():
    base = {"metrics": {**BASE, "latency_p95_ms": 1.0, "error_rate": 0.0},
            "sample_count": 25, "failed_sample_count": 0, "dataset_version": "1.0"}

    assert RAGEvaluationMetrics.from_report(base).evaluation_status == "complete"
    assert RAGEvaluationMetrics.from_report({**base, "failed_sample_count": 2}).evaluation_status == "incomplete"
    missing = {**base, "metrics": {**base["metrics"], "context_recall": None}}
    metrics = RAGEvaluationMetrics.from_report(missing)
    assert metrics.evaluation_status == "incomplete"
    assert metrics.context_recall is None  # never replaced with 0 or 1
