
from app.evaluation.quality_gate import evaluate_quality_gate
from app.evaluation.quality_gate import RAGQualityGate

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






def test_quality_gate_passes():

    gate = RAGQualityGate()

    baseline = {
        "faithfulness": 0.94,
        "answer_relevancy": 0.91,
        "context_precision": 0.89,
        "context_recall": 0.92,
    }

    candidate = {
        "faithfulness": 0.93,
        "answer_relevancy": 0.90,
        "context_precision": 0.88,
        "context_recall": 0.91,
    }

    result = gate.evaluate(
        candidate,
        baseline,
        sample_count=100,
    )

    assert result["passed"] is True


def test_quality_gate_fails_on_regression():

    gate = RAGQualityGate()

    baseline = {
        "faithfulness": 0.94,
        "answer_relevancy": 0.91,
        "context_precision": 0.89,
        "context_recall": 0.92,
    }

    candidate = {
        "faithfulness": 0.70,
        "answer_relevancy": 0.90,
        "context_precision": 0.88,
        "context_recall": 0.91,
    }

    result = gate.evaluate(
        candidate,
        baseline,
        sample_count=100,
    )

    assert result["passed"] is False


def test_quality_gate_rejects_small_dataset():

    gate = RAGQualityGate()

    result = gate.evaluate(
        candidate={},
        baseline={},
        sample_count=5,
    )

    assert result["status"] == "insufficient_data"
    assert result["passed"] is False
