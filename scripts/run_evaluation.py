"""Run the end-to-end RAG evaluation and quality gate.

    python -m scripts.run_evaluation [--save-baseline] [--limit N] [--dataset PATH]

Exit code 0 when the run passed, 1 when it failed (quality gate,
regression, failed samples, missing metrics or too few samples).
Requires PostgreSQL, Qdrant and Ollama, and EVALUATION_TENANT_ID in
.env (the tenant whose documents are searched). Every EvaluationConfig
value can be set with an EVAL_* environment variable.
"""

import argparse
import json

from app.evaluation.dataset_loader import EvaluationDatasetLoader
from app.evaluation.dataset_validator import DatasetValidator
from app.evaluation.orchestrator import EvaluationOrchestrator
from app.evaluation.orchestrator_config import EvaluationConfig
from app.evaluation.quality_gate import evaluate_quality_gate
from app.evaluation.ragas_evaluator import RAGASEvaluator
from app.evaluation.regression_config import RegressionPolicy
from app.evaluation.regression_detector import RegressionDetector
from app.evaluation.runner import RAGEvaluationRunner


# Composition root ----------------------------------------------------------

def build_dataset_loader():
    return EvaluationDatasetLoader()


def build_dataset_validator():
    return DatasetValidator()


def build_rag_runner(config: EvaluationConfig):
    # Imported here: loading the RAG service loads models.
    from app.evaluation.rag_service import RAGGenerationAdapter
    from app.evaluation.tenant import get_evaluation_tenant_id
    from app.generation import RAGGeneration

    rag = RAGGeneration()
    service = RAGGenerationAdapter(
        rag, tenant_id=get_evaluation_tenant_id(), top_k=config.top_k
    )
    return RAGEvaluationRunner(service)


def build_ragas_evaluator():
    from app.evaluation.ragas_models import judge_embeddings, judge_llm

    return RAGASEvaluator(llm=judge_llm, embeddings=judge_embeddings)


def build_regression_detector(config: EvaluationConfig):
    # One minimum sample count for the whole run.
    return RegressionDetector(
        RegressionPolicy(minimum_sample_count=config.minimum_sample_count)
    )


def build_quality_gate():
    return evaluate_quality_gate


def build_run_metadata(config: EvaluationConfig) -> dict:
    """What produced these scores: models, prompt, retrieval setup, and
    the reproducibility snapshot (git commit, prompt / dataset / code
    hashes, model digests) that a release is checked against."""

    from app.core.config import settings
    from app.release.manifest import reproducibility_snapshot

    snapshot = reproducibility_snapshot(dataset_path=config.dataset_path, top_k=config.top_k)
    return {
        "model": {
            "llm": snapshot["llm"],
            "embedding": snapshot["embedding"],
            "reranker": snapshot["reranker"],
            "judge": snapshot["judge"],
        },
        # Named version plus a hash, so an unbumped prompt edit shows.
        "prompt_version": snapshot["prompt_version"],
        "prompt_sha256": snapshot["prompt_sha256"],
        "retrieval_config": snapshot["retrieval_config"],
        "top_k": config.top_k,
        "reproducibility": snapshot,
    }


# Entry point ---------------------------------------------------------------

def warm_up_models(timeout: float = 600.0) -> None:
    """Load the generator, judge and embedding models into Ollama first.

    A cold load of llama3.1:8b (partly on CPU) took longer than the
    query-rewrite and generation timeouts, so the run's first question
    failed as an Ollama outage. Loading is setup, not query latency:
    it is done here, outside the timed samples, with its own long
    timeout. Raises if Ollama cannot load a model.
    """

    import httpx

    from app.core.config import settings

    base = settings.OLLAMA_BASE_URL.rstrip("/")
    for model in dict.fromkeys([settings.LLM_MODEL, settings.RAGAS_JUDGE_MODEL]):
        # An empty prompt only loads the model.
        httpx.post(f"{base}/api/generate", json={"model": model, "prompt": "", "keep_alive": "60m"},
                   timeout=timeout).raise_for_status()
    httpx.post(f"{base}/api/embed",
               json={"model": settings.EMBEDDING_MODEL, "input": "warm-up", "keep_alive": "60m"},
               timeout=timeout).raise_for_status()


def run_rag_evaluation(
    *, dataset: str | None = None, limit: int | None = None, save_baseline: bool = False,
) -> tuple[dict, EvaluationConfig]:
    """Run the whole evaluation; returns (report, config)."""

    config = EvaluationConfig.from_env(dataset_path=dataset)
    warm_up_models()
    orchestrator = EvaluationOrchestrator(
        config=config,
        dataset_loader=build_dataset_loader(),
        dataset_validator=build_dataset_validator(),
        rag_runner=build_rag_runner(config),
        ragas_evaluator=build_ragas_evaluator(),
        regression_detector=build_regression_detector(config),
        quality_gate=build_quality_gate(),
        run_metadata=build_run_metadata(config),
    )
    return orchestrator.run(save_baseline=save_baseline, limit=limit), config


def print_summary(report: dict, config: EvaluationConfig) -> None:
    summary = {
        key: report[key]
        for key in (
            "evaluation_id", "status", "sample_count", "failed_sample_count",
            "metrics", "regression_status", "quality_gate_status", "reasons",
            "duration_seconds",
        )
    }
    print(json.dumps(summary, indent=2))
    print(f"\nFull report: {config.report_directory}/{report['evaluation_id']}.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", help="override EvaluationConfig.dataset_path")
    parser.add_argument("--limit", type=int, help="evaluate only the first N samples (smoke run)")
    parser.add_argument(
        "--save-baseline", action="store_true",
        help="when no baseline exists, save this run as the baseline if it passes",
    )
    args = parser.parse_args()

    report, config = run_rag_evaluation(
        dataset=args.dataset, limit=args.limit, save_baseline=args.save_baseline,
    )
    print_summary(report, config)

    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
