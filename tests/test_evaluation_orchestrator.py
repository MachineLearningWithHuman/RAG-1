"""EvaluationOrchestrator with fake RAG service and judge: dataset
validation, failed samples, unanswerable questions, NaN scores,
baselines, regressions and the report. Real RAGAS scoring is checked
by running scripts.run_evaluation against the local stack."""

import json
import math

import pytest

from app.evaluation.dataset_loader import EvaluationDatasetLoader
from app.evaluation.dataset_validator import DatasetValidator
from app.evaluation.orchestrator import EvaluationOrchestrator
from app.evaluation.orchestrator_config import EvaluationConfig
from app.evaluation.quality_gate import evaluate_quality_gate
from app.evaluation.ragas_evaluator import RAGASEvaluator
from app.evaluation.regression_config import RegressionPolicy
from app.evaluation.regression_detector import RegressionDetector
from app.evaluation.runner import RAGEvaluationRunner
from app.retrieval.evidence_guard import ABSTENTION


def sample(i, answerable=True):
    return {
        "id": f"Q{i:03}",
        "question": f"Question {i}?" if answerable else f"Unknown {i}?",
        "ground_truth": f"Answer {i}." if answerable else "",
        "reference_contexts": [f"Context {i}."] if answerable else [],
        "expected_answerable": answerable,
        "category": "factual" if answerable else "unanswerable",
        "difficulty": "easy",
        "dataset_version": "1.0",
    }


def write_dataset(path, samples):
    path.write_text("\n".join(json.dumps(s) for s in samples) + "\n", encoding="utf-8")
    return path


class FakeRAG:
    """Answers with a citation; abstains on 'Unknown' questions."""

    def __init__(self, fail_on=(), abstain_on=()):
        self.fail_on, self.abstain_on = set(fail_on), set(abstain_on)

    def answer(self, question):
        if question in self.fail_on:
            raise ConnectionError("ollama down")
        if question.startswith("Unknown") or question in self.abstain_on:
            return {"answer": ABSTENTION, "abstained": True, "latency_ms": 900.0, "sources": []}
        return {
            "answer": f"The answer to {question} [S1].",
            "abstained": False,
            "latency_ms": 1000.0,
            "sources": [{"source_id": "S1", "content": "Relevant context.", "metadata": {"source": "a.txt"}}],
        }


def fake_metrics(value=0.95, overrides=None):
    overrides = overrides or {}

    def metric(name):
        async def score(record):
            result = overrides.get((name, record["id"]), value)
            if isinstance(result, Exception):
                raise result
            return result
        return score

    return {
        name: metric(name)
        for name in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
    }


@pytest.fixture
def make(tmp_path):
    def build(samples, rag=None, metrics=None, baseline=None, **config):
        dataset = write_dataset(tmp_path / "golden.jsonl", samples)
        baseline_path = tmp_path / "baselines" / "rag.json"
        if baseline is not None:
            baseline_path.parent.mkdir(parents=True)
            baseline_path.write_text(json.dumps({"metrics": baseline}), encoding="utf-8")
        cfg = EvaluationConfig(
            dataset_path=str(dataset),
            baseline_path=str(baseline_path),
            report_directory=str(tmp_path / "runs"),
            **{"minimum_sample_count": 4, **config},
        )
        return EvaluationOrchestrator(
            config=cfg,
            dataset_loader=EvaluationDatasetLoader(),
            dataset_validator=DatasetValidator(),
            rag_runner=RAGEvaluationRunner(rag or FakeRAG()),
            ragas_evaluator=RAGASEvaluator(metrics=metrics or fake_metrics()),
            regression_detector=RegressionDetector(
                RegressionPolicy(minimum_sample_count=cfg.minimum_sample_count)
            ),
            quality_gate=evaluate_quality_gate,
            run_metadata={"model": {"llm": "fake"}},
        )
    return build


SAMPLES = [sample(1), sample(2), sample(3), sample(4, answerable=False)]
GOOD_BASELINE = {
    "faithfulness": 0.95, "answer_relevancy": 0.95, "context_precision": 0.95,
    "context_recall": 0.95, "citation_validity": 1.0, "abstention_correctness": 1.0,
    "latency_ms": 1000.0,
}


def test_passing_run_and_report(make, tmp_path):
    report = make(SAMPLES, baseline=GOOD_BASELINE, minimum_sample_count=1).run()

    assert report["status"] == "passed", report["reasons"]
    assert report["metrics"] == {
        "faithfulness": 0.95, "answer_relevancy": 0.95, "context_precision": 0.95,
        "context_recall": 0.95, "citation_validity": 1.0, "abstention_correctness": 1.0,
        "latency_ms": 1000.0, "latency_p95_ms": 1000.0, "error_rate": 0.0,
    }
    assert report["sample_count"] == 4 and report["answerable_count"] == 3
    assert report["regression_status"] == "passed" and report["quality_gate_status"] == "passed"
    assert report["model"] == {"llm": "fake"}
    assert len(report["samples"]) == 4

    latest = json.loads((tmp_path / "runs" / "latest.json").read_text(encoding="utf-8"))
    assert latest["evaluation_id"] == report["evaluation_id"]
    assert (tmp_path / "runs" / f"{report['evaluation_id']}.json").exists()


def test_unanswerable_samples_are_not_scored_by_ragas(make):
    report = make(SAMPLES, baseline=GOOD_BASELINE, minimum_sample_count=1).run()

    unanswerable = next(s for s in report["samples"] if s["id"] == "Q004")
    assert unanswerable["scores"] == {}
    assert unanswerable["abstention_correct"] is True
    assert unanswerable["citation_valid"] is None


def test_invalid_dataset_raises(make):
    bad = dict(sample(1))
    del bad["ground_truth"]

    with pytest.raises(ValueError, match="Invalid dataset"):
        make([bad]).run()


def test_empty_dataset_raises(make):
    with pytest.raises(ValueError, match="no evaluation samples"):
        make([]).run()


def test_failed_rag_call_is_a_failure_not_missing_data(make):
    rag = FakeRAG(fail_on={"Question 2?"})

    report = make(SAMPLES, rag=rag, baseline=GOOD_BASELINE, minimum_sample_count=1).run()

    assert report["status"] == "failed"
    assert report["failures"] == [{"id": "Q002", "error": "rag_call: ConnectionError"}]
    assert any("1 failed sample" in reason for reason in report["reasons"])


@pytest.mark.parametrize("bad_score", [math.nan, math.inf, 1.7, None, RuntimeError("judge timeout")])
def test_non_finite_or_failed_metric_fails_the_run(make, bad_score):
    metrics = fake_metrics(overrides={("faithfulness", "Q001"): bad_score})

    report = make(SAMPLES, metrics=metrics, baseline=GOOD_BASELINE, minimum_sample_count=1).run()

    assert report["status"] == "failed"
    assert report["failures"][0]["id"] == "Q001"
    assert report["failures"][0]["error"].startswith("faithfulness:")


def test_abstaining_on_an_answerable_question_scores_zero(make):
    rag = FakeRAG(abstain_on={"Question 1?"})

    report = make(SAMPLES, rag=rag, baseline=GOOD_BASELINE, minimum_sample_count=1).run()

    q1 = next(s for s in report["samples"] if s["id"] == "Q001")
    assert q1["abstention_correct"] is False
    # Nothing retrieved: every metric is 0, never skipped.
    assert q1["scores"] == {
        "faithfulness": 0.0, "answer_relevancy": 0.0,
        "context_precision": 0.0, "context_recall": 0.0,
    }
    assert report["metrics"]["abstention_correctness"] == 0.75
    assert report["status"] == "failed"  # quality gate requires 1.0


def test_too_few_samples_fails(make):
    report = make(SAMPLES, baseline=GOOD_BASELINE, minimum_sample_count=20).run()

    assert report["status"] == "failed"
    assert any("insufficient samples: 4 < 20" in reason for reason in report["reasons"])


def test_regression_against_baseline_fails(make):
    baseline = {**GOOD_BASELINE, "faithfulness": 0.99, "context_recall": 0.99}

    report = make(SAMPLES, metrics=fake_metrics(0.90), baseline=baseline,
                  minimum_sample_count=1).run()

    assert report["regression"]["metrics"]["faithfulness"]["status"] == "regression"
    assert "regression check: failed" in report["reasons"]


def test_regression_can_be_reported_without_failing(make):
    baseline = {**GOOD_BASELINE, "faithfulness": 0.99}

    report = make(SAMPLES, metrics=fake_metrics(0.90), baseline=baseline,
                  minimum_sample_count=1, fail_on_regression=False).run()

    assert report["regression_status"] == "failed"  # still reported
    assert report["status"] == "passed"


def test_missing_baseline_fails_unless_one_is_created(make, tmp_path):
    report = make(SAMPLES, minimum_sample_count=1).run()
    assert report["status"] == "failed"
    assert any("no baseline" in reason for reason in report["reasons"])

    report = make(SAMPLES, minimum_sample_count=1).run(save_baseline=True)
    assert report["status"] == "passed"
    assert report["regression_status"] == "baseline_created"
    saved = json.loads((tmp_path / "baselines" / "rag.json").read_text(encoding="utf-8"))
    assert saved["metrics"]["faithfulness"] == 0.95


def test_failing_run_never_becomes_the_baseline(make, tmp_path):
    report = make(SAMPLES, metrics=fake_metrics(0.5), minimum_sample_count=1).run(save_baseline=True)

    assert report["status"] == "failed"
    assert not (tmp_path / "baselines" / "rag.json").exists()


def test_loader_reads_json_and_jsonl(tmp_path):
    jsonl = write_dataset(tmp_path / "d.jsonl", [sample(1), sample(2)])
    as_json = tmp_path / "d.json"
    as_json.write_text(json.dumps([sample(1), sample(2)]), encoding="utf-8")

    loader = EvaluationDatasetLoader()
    assert loader.load(jsonl) == loader.load(as_json)


def test_config_from_env(monkeypatch):
    monkeypatch.setenv("EVAL_MINIMUM_SAMPLE_COUNT", "50")
    monkeypatch.setenv("EVAL_FAIL_ON_REGRESSION", "false")
    monkeypatch.setenv("EVAL_RAG_VERSION", "2.1")

    config = EvaluationConfig.from_env(dataset_path="other.jsonl")

    assert config.minimum_sample_count == 50
    assert config.fail_on_regression is False
    assert config.rag_version == "2.1"
    assert config.dataset_path == "other.jsonl"


def test_abstention_with_context_still_scores_retrieval():
    evaluator = RAGASEvaluator(metrics=fake_metrics(0.8))
    record = {
        "id": "Q1", "status": "ok", "expected_answerable": True, "abstained": True,
        "user_input": "q", "response": ABSTENTION, "reference": "a",
        "retrieved_contexts": ["Relevant context."],
    }

    evaluator.run([record])

    assert record["scores"] == {
        "faithfulness": 0.0, "answer_relevancy": 0.0,
        "context_precision": 0.8, "context_recall": 0.8,
    }
