
import json
from pathlib import Path
from statistics import mean

from app.reranking import RAGReranker
from app.evaluation.tenant import get_evaluation_tenant_id

from app.evaluation.metrics import (
    recall_at_k,
    precision_at_k,
    reciprocal_rank,
    ndcg_at_k
)


DATASET = Path(
    "app/evaluation/golden_dataset.json"
)

K = 2


def main():

    with open(DATASET, encoding="utf-8") as file:
        dataset = json.load(file)

    reranker = RAGReranker()

    metric_results = {
        "recall": [],
        "precision": [],
        "mrr": [],
        "ndcg": []
    }

    print("\nSTARTING RETRIEVAL EVALUATION")

    for item in dataset:

        print("\n" + "=" * 70)
        print("ID:", item["id"])
        print("QUESTION:", item["question"])

        results = reranker.rerank(
            item["question"],
            candidate_k=10,
            final_k=K,
            tenant_id=get_evaluation_tenant_id(),
        )

        # Unanswerable queries are evaluated separately.
        if not item["answerable"]:

            print("ANSWERABLE:", False)
            print("ABSTENTION TEST: Pending calibration")

            if results:
                print(
                    "Highest reranker score:",
                    results[0]["rerank_score"]
                )

            continue

        relevant = set(item["relevant_start_indices"])

        recall = recall_at_k(results, relevant, K)
        precision = precision_at_k(results, relevant, K)
        mrr = reciprocal_rank(results, relevant)
        ndcg = ndcg_at_k(results, relevant, K)

        metric_results["recall"].append(recall)
        metric_results["precision"].append(precision)
        metric_results["mrr"].append(mrr)
        metric_results["ndcg"].append(ndcg)

        print("Relevant chunks:", relevant)

        for result in results:

            print(
                "Rank:",
                result["rank"],
                "Start index:",
                result["metadata"].get("start_index"),
                "Rerank score:",
                result["rerank_score"]
            )

        print("Recall@K:", recall)
        print("Precision@K:", precision)
        print("MRR:", mrr)
        print("nDCG@K:", ndcg)

    print("\n" + "=" * 70)
    print("AGGREGATE RETRIEVAL RESULTS")

    for metric, values in metric_results.items():

        print(
            metric,
            round(mean(values), 4) if values else "N/A"
        )


if __name__ == "__main__":
    main()
