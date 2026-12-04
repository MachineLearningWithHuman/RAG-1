
from app.evaluation.regression_detector import (
    compare_evaluation_runs,
)


def test_detect_faithfulness_regression():

    baseline = {
        "faithfulness": 0.95,
        "answer_relevancy": 0.90,
        "context_precision": 0.90,
        "context_recall": 0.90,
        "citation_validity": 1.0,
        "abstention_correctness": 1.0,
    }

    candidate = {
        "faithfulness": 0.80,
        "answer_relevancy": 0.90,
        "context_precision": 0.90,
        "context_recall": 0.90,
        "citation_validity": 1.0,
        "abstention_correctness": 1.0,
    }

    report = compare_evaluation_runs(baseline, candidate)

    assert report.has_regression is True
    assert any("faithfulness" in x for x in report.regressions)


def test_stable_metrics():

    metrics = {
        "faithfulness": 0.95,
        "answer_relevancy": 0.90,
        "context_precision": 0.90,
        "context_recall": 0.90,
        "citation_validity": 1.0,
        "abstention_correctness": 1.0,
    }

    report = compare_evaluation_runs(metrics, metrics)

    assert report.has_regression is False


def test_missing_metrics_are_not_comparable():

    report = compare_evaluation_runs(
        {"faithfulness": 0.95},
        {"faithfulness": 0.90},
    )

    assert report.comparisons["faithfulness"]["status"] == "stable"
    assert report.comparisons["answer_relevancy"]["status"] == "not_comparable"
