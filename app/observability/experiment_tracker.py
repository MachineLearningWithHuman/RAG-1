import json
import mlflow

from app.observability.mlflow_config import configure_mlflow


def log_rag_experiment(
    run_name: str,
    config: dict,
    metrics: dict,
    evaluation_results: dict,
):
    configure_mlflow()

    with mlflow.start_run(run_name=run_name):

        # Record configuration
        mlflow.log_params(config)

        # Record evaluation metrics
        valid_metrics = {
            key: float(value)
            for key, value in metrics.items()
            if value is not None
        }

        mlflow.log_metrics(valid_metrics)

        # Save detailed evaluation output
        with open(
            "evaluation_results.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                evaluation_results,
                file,
                indent=2,
                ensure_ascii=False,
            )

        mlflow.log_artifact("evaluation_results.json")

        return mlflow.active_run().info.run_id

def release_params(manifest: dict) -> dict:
    """MLflow parameters identifying a release: names, digests, hashes,
    dataset and retrieval configuration (no credentials, no tenant data)."""

    evaluation = manifest["evaluation"]
    params = {
        "release_id": manifest["release_id"],
        "git_commit": manifest["code"]["git_commit"],
        "generator": manifest["generator"]["name"],
        "generator_digest": manifest["generator"]["digest"],
        "embedding": manifest["embedding"]["name"],
        "embedding_digest": manifest["embedding"]["digest"],
        "embedding_dimension": manifest["embedding"]["dimension"],
        "qdrant_collection": manifest["embedding"].get("collection"),
        "reranker": manifest["reranker"]["name"],
        "reranker_revision": manifest["reranker"].get("revision"),
        "prompt_name": manifest["prompt"]["name"],
        "prompt_version": manifest["prompt"]["version"],
        "prompt_hash": manifest["prompt"]["sha256"],
        "dataset_version": evaluation["dataset_version"],
        "dataset_hash": evaluation.get("dataset_sha256"),
        "evaluation_id": evaluation.get("evaluation_id"),
        "evaluation_code_hash": evaluation.get("code_sha256"),
        "ragas_version": evaluation.get("ragas_version"),
        "retrieval_method": manifest["retrieval"]["method"],
        "candidate_k": manifest["retrieval"]["candidate_k"],
        "final_k": manifest["retrieval"]["final_k"],
    }
    for key, value in (manifest["retrieval"].get("config") or {}).items():
        params[f"retrieval_{key}"] = value
    return params


def log_release_experiment(
    manifest: dict,
    metrics: dict,
    *,
    evaluation_summary: dict,
    comparison: dict | None = None,
) -> str:
    """Log one release candidate to MLflow and return the run ID.

    Only call with metrics produced by the evaluation pipeline
    (scripts.run_evaluation), never with placeholder values. The run is
    tagged release_status=pending; record_promotion() records the
    decision on it. A run whose decision was never recorded therefore
    stays pending, never approved.
    """

    configure_mlflow()

    with mlflow.start_run(run_name=manifest["release_id"]) as run:
        mlflow.log_params(release_params(manifest))
        mlflow.log_metrics({
            key: float(value)
            for key, value in metrics.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        })
        mlflow.set_tags({
            "release_status": "pending",
            "environment": manifest.get("environment", ""),
        })
        mlflow.log_dict(manifest, "release_manifest.json")
        mlflow.log_dict(evaluation_summary, "evaluation_summary.json")
        if comparison is not None:
            mlflow.log_dict(comparison, "baseline_comparison.json")
        return run.info.run_id


def record_promotion(
    run_id: str,
    approved: bool,
    reason: str,
    decision: dict | None = None,
) -> None:
    """Record a promotion decision on an existing MLflow run.

    This records the decision; it neither authorizes nor deploys
    anything. Use the run ID MLflow returned for the candidate.
    """

    configure_mlflow()
    client = mlflow.MlflowClient()
    client.get_run(run_id)  # fails on an unknown run ID
    client.set_tag(run_id, "release_status", "approved" if approved else "rejected")
    # MLflow tag values are limited to 5000 characters.
    client.set_tag(run_id, "promotion_reason", reason[:5000])
    if decision is not None:
        client.log_dict(run_id, decision, "release_decision.json")
