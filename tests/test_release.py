"""Release manifest integrity, the approval policy, prompt hashing and
MLflow release logging (local sqlite tracking store, no server)."""

import copy
import json

import mlflow
import pytest

from app.observability import mlflow_config
from app.observability.experiment_tracker import log_release_experiment, record_promotion
from app.observability.prompt_versioning import load_prompt, prompt_metadata, prompt_sha256
from app.release.manifest import (
    check_integrity,
    resolve_manifest,
    retrieval_method,
    text_sha256,
)
from app.release.policy import decide_release
from app.release.pipeline import evaluation_summary

RETRIEVAL = {"enable_routing": False, "default_strategy": "hybrid", "retrieval_k": 10}

SNAPSHOT = {
    "git_commit": "a" * 40, "git_dirty_files": 0,
    "prompt_version": "rag_prompt_v1", "prompt_sha256": "p" * 64,
    "dataset_path": "golden.jsonl", "dataset_sha256": "d" * 64,
    "evaluation_code_sha256": "e" * 64, "ragas_version": "0.4.4",
    "llm": "llama3.1:8b", "llm_digest": "g" * 64,
    "embedding": "nomic-embed-text", "embedding_digest": "n" * 64,
    "embedding_dimension": 768,
    "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2", "reranker_revision": "r" * 40,
    "retrieval_config": RETRIEVAL, "top_k": 3,
}

DECLARED = {
    "release_id": "rag-0.1.0",
    "environment": "development",
    "generator": {"provider": "ollama", "name": "llama3.1:8b", "digest": "RECORD_ACTUAL_MODEL_DIGEST"},
    "embedding": {"name": "nomic-embed-text", "dimension": 768},
    "reranker": {"name": "cross-encoder/ms-marco-MiniLM-L-6-v2"},
    "retrieval": {"method": "hybrid_rrf", "candidate_k": 10, "final_k": 3},
    "prompt": {"name": "rag_prompt_v1", "version": "1", "sha256": "RECORD_ACTUAL_PROMPT_HASH"},
    "evaluation": {"dataset_version": "1.0", "status": "pending"},
}

QDRANT = {"collection": "enterprise_knowledge_hybrid", "dimension": 768}

PASSING_METRICS = {
    "faithfulness": 0.9, "answer_relevancy": 0.9, "context_precision": 0.9,
    "context_recall": 0.9, "citation_validity": 1.0, "abstention_correctness": 1.0,
    "latency_ms": 2500.0, "latency_p95_ms": 6000.0, "error_rate": 0.0,
}

SECURITY_OK = {"ran": True, "exit_code": 0, "tests": 40, "failures": 0, "errors": 0, "skipped": 0}


def make_report(**changes):
    report = {
        "evaluation_id": "eval-1", "status": "passed", "dataset_version": "1.0",
        "dataset_path": "golden.jsonl", "sample_count": 25, "failed_sample_count": 0,
        "metrics": dict(PASSING_METRICS), "regression": {"status": "passed"},
        "reproducibility": dict(SNAPSHOT),
        "samples": [{
            "id": "Q1", "user_input": "What is the salary of employee 4711?",
            "response": "It is 99,000 [S1].", "sources": [{"content": "salary 99,000"}],
            "scores": {"faithfulness": 0.9}, "abstained": False, "status": "ok",
        }],
    }
    report.update(changes)
    return report


def integrity(declared=DECLARED, snapshot=SNAPSHOT, report=None, qdrant=QDRANT):
    return check_integrity(declared, snapshot, report or make_report(), qdrant)


# Prompt hashing ------------------------------------------------------------

def test_the_live_prompt_file_is_not_empty():
    assert "ONLY the retrieved context" in load_prompt("rag_prompt_v1")


def test_empty_prompt_file_is_rejected(tmp_path):
    empty = tmp_path / "rag_prompt_v9.txt"
    empty.write_text("  \n", encoding="utf-8")

    with pytest.raises(ValueError, match="empty"):
        prompt_metadata(str(empty))


def test_prompt_hash_ignores_line_endings(tmp_path):
    lf, crlf = tmp_path / "lf.txt", tmp_path / "crlf.txt"
    lf.write_bytes(b"Rule one.\nRule two.\n")
    crlf.write_bytes(b"Rule one.\r\nRule two.\r\n")

    assert prompt_metadata(str(lf))["sha256"] == prompt_metadata(str(crlf))["sha256"]
    assert prompt_sha256("Rule one.\r\n") == prompt_sha256("Rule one.\n")
    assert text_sha256(lf) == text_sha256(crlf)


# Integrity -----------------------------------------------------------------

def test_consistent_release_has_integrity():
    assert integrity() == []


def test_placeholders_are_filled_from_the_system():
    manifest = resolve_manifest(DECLARED, SNAPSHOT, make_report(), QDRANT)

    assert manifest["generator"]["digest"] == SNAPSHOT["llm_digest"]
    assert manifest["prompt"]["sha256"] == SNAPSHOT["prompt_sha256"]
    assert manifest["code"]["git_commit"] == SNAPSHOT["git_commit"]
    assert manifest["evaluation"]["dataset_sha256"] == SNAPSHOT["dataset_sha256"]
    assert "RECORD_ACTUAL" not in json.dumps(manifest)
    assert DECLARED["prompt"]["sha256"] == "RECORD_ACTUAL_PROMPT_HASH"  # not mutated


def test_uncommitted_code_fails_integrity():
    failures = integrity(snapshot={**SNAPSHOT, "git_dirty_files": 3},
                         report=make_report(reproducibility={**SNAPSHOT, "git_dirty_files": 3}))

    assert any("3 uncommitted" in f for f in failures)
    assert "evaluation ran on uncommitted code" in failures


@pytest.mark.parametrize("field", ["git_commit", "llm_digest", "prompt_sha256",
                                   "dataset_sha256", "reranker_revision"])
def test_missing_identifier_fails_integrity(field):
    snapshot = {**SNAPSHOT, field: None}

    failures = integrity(snapshot=snapshot, report=make_report(reproducibility=snapshot))

    assert any("not recorded" in f for f in failures), failures


def test_pinned_value_must_match_the_system():
    declared = copy.deepcopy(DECLARED)
    declared["prompt"]["sha256"] = "0" * 64

    failures = integrity(declared=declared)

    assert any(f.startswith("prompt.sha256: manifest pins") for f in failures)


def test_embedding_dimension_mismatch_fails():
    failures = integrity(qdrant={**QDRANT, "dimension": 1024})

    assert any("embedding dimension mismatch" in f for f in failures)


def test_unreachable_qdrant_fails():
    failures = integrity(qdrant={**QDRANT, "dimension": None})

    assert any("Qdrant collection" in f and "not recorded" in f for f in failures)


def test_report_from_a_different_system_fails():
    report = make_report(reproducibility={**SNAPSHOT, "prompt_sha256": "old" * 20})

    failures = integrity(report=report)

    assert any("prompt_sha256 differs" in f for f in failures)


def test_report_without_reproducibility_record_fails():
    report = make_report()
    del report["reproducibility"]

    assert any("no reproducibility record" in f for f in integrity(report=report))


def test_dataset_version_must_match_the_manifest():
    declared = copy.deepcopy(DECLARED)
    declared["evaluation"]["dataset_version"] = "v1"

    failures = integrity(declared=declared)

    assert any("evaluation.dataset_version" in f for f in failures)


def test_retrieval_configuration_is_checked():
    declared = copy.deepcopy(DECLARED)
    declared["retrieval"]["candidate_k"] = 20

    assert any("retrieval.candidate_k" in f for f in integrity(declared=declared))
    assert retrieval_method(RETRIEVAL) == "hybrid_rrf"
    assert retrieval_method({**RETRIEVAL, "default_strategy": "dense"}) == "dense"
    assert retrieval_method({**RETRIEVAL, "enable_routing": True}) == "routed"


# Approval policy -----------------------------------------------------------

def test_release_is_approved_when_every_check_passes():
    decision = decide_release(make_report(), [], SECURITY_OK)

    assert decision.approved, decision.reasons
    assert set(decision.checks) == {
        "absolute_quality", "regression", "integrity", "evaluation", "security_tests",
    }


@pytest.mark.parametrize("change, reason", [
    ({"metrics": {**PASSING_METRICS, "faithfulness": 0.84}}, "absolute_quality: threshold failure: faithfulness"),
    ({"metrics": {**PASSING_METRICS, "citation_validity": 0.95}}, "absolute_quality: threshold failure: citation_validity"),
    ({"metrics": {**PASSING_METRICS, "abstention_correctness": None}}, "absolute_quality: missing metric: abstention_correctness"),
    ({"metrics": {**PASSING_METRICS, "latency_p95_ms": 45000.0}}, "absolute_quality: SLO failure: p95 latency"),
    ({"metrics": {**PASSING_METRICS, "error_rate": 0.04}}, "absolute_quality: SLO failure: error rate"),
    ({"metrics": {**PASSING_METRICS, "error_rate": None}}, "absolute_quality: missing metric: error_rate"),
    ({"regression": {"status": "no_baseline"}}, "regression: no baseline"),
    ({"regression": {"status": "failed"}}, "regression: status failed"),
    ({"sample_count": 4}, "absolute_quality: insufficient evaluation samples: 4 < 20"),
    ({"failed_sample_count": 1}, "absolute_quality: evaluation incomplete"),
    ({"status": "failed"}, "evaluation: evaluation status"),
])
def test_each_failing_check_rejects_the_release(change, reason):
    decision = decide_release(make_report(**change), [], SECURITY_OK)

    assert not decision.approved
    assert any(r.startswith(reason) for r in decision.reasons), decision.reasons


def test_integrity_failure_rejects_the_release():
    decision = decide_release(make_report(), ["git commit: not recorded"], SECURITY_OK)

    assert not decision.approved
    assert "integrity: git commit: not recorded" in decision.reasons


@pytest.mark.parametrize("security, reason", [
    (None, "not run"),
    ({**SECURITY_OK, "skipped": 40, "exit_code": 0}, "40 skipped"),
    ({**SECURITY_OK, "failures": 1, "exit_code": 1}, "1 failed"),
    ({**SECURITY_OK, "tests": 0, "exit_code": 5}, "no tests collected"),
])
def test_security_tests_must_run_and_pass(security, reason):
    decision = decide_release(make_report(), [], security)

    assert not decision.approved
    assert any(reason in r for r in decision.reasons), decision.reasons


# MLflow --------------------------------------------------------------------

def test_release_is_logged_to_mlflow_without_content(tmp_path, monkeypatch):
    monkeypatch.setattr(mlflow_config, "TRACKING_URI", f"sqlite:///{tmp_path.as_posix()}/mlflow.db")
    monkeypatch.setattr(mlflow_config, "EXPERIMENT_NAME", "release-test")
    report = make_report()
    manifest = resolve_manifest(DECLARED, SNAPSHOT, report, QDRANT)
    decision = decide_release(report, [], SECURITY_OK).to_dict()

    run_id = log_release_experiment(
        manifest, report["metrics"], evaluation_summary=evaluation_summary(report),
    )
    assert mlflow.get_run(run_id).data.tags["release_status"] == "pending"
    record_promotion(run_id, True, "all gates passed", decision)

    run = mlflow.get_run(run_id)
    assert run.info.run_name == "rag-0.1.0"
    assert run.data.params["prompt_hash"] == SNAPSHOT["prompt_sha256"]
    assert run.data.params["git_commit"] == SNAPSHOT["git_commit"]
    assert run.data.params["generator_digest"] == SNAPSHOT["llm_digest"]
    assert run.data.params["dataset_hash"] == SNAPSHOT["dataset_sha256"]
    assert run.data.params["embedding_dimension"] == "768"
    assert run.data.metrics["faithfulness"] == 0.9
    assert run.data.tags["release_status"] == "approved"
    assert run.data.tags["promotion_reason"] == "all gates passed"

    artifacts = tmp_path / "artifacts"
    mlflow.artifacts.download_artifacts(run_id=run_id, dst_path=str(artifacts))
    assert {p.name for p in artifacts.iterdir()} == {
        "release_manifest.json", "release_decision.json", "evaluation_summary.json",
    }
    logged = "".join(p.read_text(encoding="utf-8") for p in artifacts.iterdir())
    assert "4711" not in logged and "99,000" not in logged  # no question, answer or sources
    assert json.loads((artifacts / "evaluation_summary.json").read_text())["samples"][0]["scores"]


def test_promotion_of_an_unknown_run_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(mlflow_config, "TRACKING_URI", f"sqlite:///{tmp_path.as_posix()}/mlflow.db")

    with pytest.raises(mlflow.exceptions.MlflowException):
        record_promotion("0" * 32, True, "no such run")


def test_first_release_may_create_the_baseline():
    report = make_report(regression={"status": "no_baseline"}, regression_status="baseline_created")

    assert decide_release(report, [], SECURITY_OK, first_release=True).approved
    later = decide_release(report, [], SECURITY_OK, first_release=False)
    assert not later.approved
    assert any("earlier release was approved" in r for r in later.reasons)
