
from app.evaluation.quality_gate import evaluate_quality_gate


def test_all_metrics_pass():
    metrics = {
        "faithfulness": 0.95,
        "answer_relevancy": 0.91,
        "context_precision": 0.90,
        "context_recall": 0.92,
        "citation_validity": 1.0,
        "abstention_correctness": 1.0,
    }

    result = evaluate_quality_gate(metrics)

    assert result.passed is True
    assert result.failures == []


def test_faithfulness_failure():
    metrics = {
        "faithfulness": 0.60,
        "answer_relevancy": 0.91,
        "context_precision": 0.90,
        "context_recall": 0.92,
        "citation_validity": 1.0,
        "abstention_correctness": 1.0,
    }

    result = evaluate_quality_gate(metrics)

    assert result.passed is False
    assert any(
        "faithfulness" in failure
        for failure in result.failures
    )


def test_missing_metric_fails():
    result = evaluate_quality_gate({
        "faithfulness": 0.95,
    })

    assert result.passed is False
    assert len(result.failures) == 5


def test_invalid_metric_fails():
    metrics = {
        "faithfulness": 1.5,
        "answer_relevancy": 0.91,
        "context_precision": 0.90,
        "context_recall": 0.92,
        "citation_validity": 1.0,
        "abstention_correctness": 1.0,
    }

    result = evaluate_quality_gate(metrics)

    assert result.passed is False
