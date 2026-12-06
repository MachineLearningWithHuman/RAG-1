"""Evaluate query routing by its effect on retrieval, not only by labels.

For each question in routing_dataset.json:
- routing: the strategy the router picks (rule / LLM / fallback),
  whether it matches the expected one, and how long routing took;
- retrieval: Recall@K and reciprocal rank of EVERY strategy, so the
  router's choice can be compared with the best available strategy;
- end to end (--e2e): latency of the full ask() pipeline with routing.

Relevance labels are "source:start_index" (start_index alone is not
unique: every document has a chunk at 0).

Cost: Ollama runs locally, so there is no per-token bill; cost is
reported as LLM calls per query (each one is GPU time). Pass
--usd-per-llm-call to price a hosted model.

Run:
    python -m app.evaluation.evaluate_routing [--k 3] [--e2e]
Writes data/processed/routing_evaluation.json.
"""

import argparse
import json
import time
from pathlib import Path
from statistics import mean

from app.evaluation.tenant import get_evaluation_tenant_id
from app.retrieval.hybrid_retrieval import HybridRetriever
from app.retrieval.query_router import QueryRouter
from app.retrieval.retrieval_dispatcher import RetrievalDispatcher
from app.retrieval.router_schema import QueryRoute, RetrievalStrategy

DATASET = Path("app/evaluation/routing_dataset.json")
OUTPUT = Path("data/processed/routing_evaluation.json")

# LLM calls a strategy makes during retrieval (multi-query generation).
RETRIEVAL_LLM_CALLS = {"multi_query": 1}


def chunk_key(result: dict) -> str:
    metadata = result.get("metadata", {})
    return f"{metadata.get('source')}:{metadata.get('start_index')}"


def recall_at_k(results, relevant: set, k: int):
    if not relevant:
        return None
    return len({chunk_key(r) for r in results[:k]} & relevant) / len(relevant)


def reciprocal_rank(results, relevant: set, k: int):
    if not relevant:
        return None
    for rank, result in enumerate(results[:k], start=1):
        if chunk_key(result) in relevant:
            return 1.0 / rank
    return 0.0


def average(values):
    values = [v for v in values if v is not None]
    return round(mean(values), 3) if values else None


def forced(strategy: RetrievalStrategy) -> QueryRoute:
    return QueryRoute(strategy=strategy, reason="evaluation", complexity="n/a")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--e2e", action="store_true", help="also time the full ask() pipeline")
    parser.add_argument("--usd-per-llm-call", type=float, default=0.0)
    args = parser.parse_args()

    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    tenant_id = get_evaluation_tenant_id()

    router = QueryRouter()
    hybrid = HybridRetriever()
    dispatcher = RetrievalDispatcher.from_hybrid(hybrid)

    rows = []

    for item in dataset:
        question = item["question"]
        relevant = set(item["relevant"])

        started = time.perf_counter()
        route, method = router.route_with_method(question)
        routing_seconds = time.perf_counter() - started

        by_strategy = {}
        for strategy in RetrievalStrategy:
            started = time.perf_counter()
            out = dispatcher.retrieve(question, forced(strategy), tenant_id=tenant_id, k=args.k)
            by_strategy[strategy.value] = {
                "executed_as": out["strategy"],
                "recall": recall_at_k(out["results"], relevant, args.k),
                "rr": reciprocal_rank(out["results"], relevant, args.k),
                "seconds": round(time.perf_counter() - started, 3),
            }

        chosen = by_strategy[route.strategy.value]
        llm_calls = (1 if method == "llm" else 0) + RETRIEVAL_LLM_CALLS.get(route.strategy.value, 0)

        rows.append({
            "id": item["id"],
            "expected": item["expected_strategy"],
            "routed": route.strategy.value,
            "method": method,
            "correct": route.strategy.value == item["expected_strategy"],
            "routing_seconds": round(routing_seconds, 3),
            "routed_recall": chosen["recall"],
            "routed_rr": chosen["rr"],
            "best_recall": max((s["recall"] for s in by_strategy.values() if s["recall"] is not None), default=None),
            "retrieval_llm_calls": llm_calls,
            "by_strategy": by_strategy,
        })

    if args.e2e:
        from app.generation import RAGGeneration

        rag = RAGGeneration()
        rag.query_router, rag.dispatcher = router, dispatcher
        rewriter_calls = 1 if rag.query_rewriter is not None else 0
        for row, item in zip(rows, dataset):
            started = time.perf_counter()
            rag.ask(item["question"], k=args.k, tenant_id=tenant_id)
            row["e2e_seconds"] = round(time.perf_counter() - started, 3)
            # + rewrite (if enabled) + generation
            row["llm_calls"] = row["retrieval_llm_calls"] + rewriter_calls + 1

    calls_key = "llm_calls" if args.e2e else "retrieval_llm_calls"
    summary = {
        "k": args.k,
        "questions": len(rows),
        "routing_accuracy": round(mean(r["correct"] for r in rows), 3),
        "rule_coverage": round(mean(r["method"] == "rule" for r in rows), 3),
        "avg_routing_seconds": {
            method: average([r["routing_seconds"] for r in rows if r["method"] == method])
            for method in ("rule", "llm", "fallback")
        },
        "routed_recall_at_k": average([r["routed_recall"] for r in rows]),
        "routed_mrr": average([r["routed_rr"] for r in rows]),
        "oracle_recall_at_k": average([r["best_recall"] for r in rows]),
        "by_strategy": {
            s.value: {
                "recall_at_k": average([r["by_strategy"][s.value]["recall"] for r in rows]),
                "mrr": average([r["by_strategy"][s.value]["rr"] for r in rows]),
                "avg_retrieval_seconds": average([r["by_strategy"][s.value]["seconds"] for r in rows]),
            }
            for s in RetrievalStrategy
        },
        "avg_e2e_seconds": average([r.get("e2e_seconds") for r in rows]) if args.e2e else None,
        "avg_llm_calls_per_query": average([r[calls_key] for r in rows]),
        "cost_per_query_usd": round(
            average([r[calls_key] for r in rows]) * args.usd_per_llm_call, 6
        ),
    }

    print(f"\nROUTING  (K={args.k})")
    print(f"{'id':6} {'expected':18} {'routed':18} {'method':9} {'ok':3} {'route s':>8} {'recall':>7} {'best':>6}")
    for r in rows:
        print(
            f"{r['id']:6} {r['expected']:18} {r['routed']:18} {r['method']:9} "
            f"{'Y' if r['correct'] else 'N':3} {r['routing_seconds']:8.3f} "
            f"{'-' if r['routed_recall'] is None else f'{r['routed_recall']:.2f}':>7} "
            f"{'-' if r['best_recall'] is None else f'{r['best_recall']:.2f}':>6}"
        )

    print(f"\nRETRIEVAL BY STRATEGY  (every strategy on every question)")
    print(f"{'strategy':18} {'Recall@K':>9} {'MRR':>6} {'avg s':>7}")
    for name, s in summary["by_strategy"].items():
        print(f"{name:18} {str(s['recall_at_k']):>9} {str(s['mrr']):>6} {str(s['avg_retrieval_seconds']):>7}")

    print("\nSUMMARY")
    for key in (
        "routing_accuracy", "rule_coverage", "avg_routing_seconds", "routed_recall_at_k",
        "routed_mrr", "oracle_recall_at_k", "avg_e2e_seconds",
        "avg_llm_calls_per_query", "cost_per_query_usd",
    ):
        print(f"  {key}: {summary[key]}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print(f"\nWritten to {OUTPUT}")


if __name__ == "__main__":
    main()
