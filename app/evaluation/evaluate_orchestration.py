"""Compare retrieval-orchestration configurations on the same questions.

Experiments (app/evaluation/golden_dataset.json, evaluation tenant):
  A  baseline   hybrid retrieval -> generation
  B  advanced   rewrite -> routing -> hybrid / multi-query (RRF) ->
                rerank -> compression -> generation
  C  ablations  B with one component switched off at a time

Per experiment: Recall@K, Precision@K, MRR and nDCG@K of the final
context; citation validity; abstention correctness; P50/P95 end-to-end
latency; LLM calls and cost per query; with --ragas also Faithfulness,
Context Recall and Answer Relevancy (local judge model, slow).

Keep a component only if removing it (its C row) measurably hurts
quality enough to justify its latency and LLM calls.

    python -m app.evaluation.evaluate_orchestration [--k 2] [--repeats 3] [--ragas]

Writes data/processed/orchestration_evaluation.json.
"""

import argparse
import asyncio
import json
import math
import re
import time
from dataclasses import replace
from pathlib import Path
from statistics import mean, median

from app.evaluation.tenant import get_evaluation_tenant_id
from app.retrieval.orchestration_config import RetrievalConfig

DATASET = Path("app/evaluation/golden_dataset.json")
OUTPUT = Path("data/processed/orchestration_evaluation.json")

ADVANCED = RetrievalConfig(
    enable_query_rewriting=True,
    enable_routing=True,
    enable_multi_query=True,
    enable_reranking=True,
    enable_compression=True,
)

EXPERIMENTS = {
    "A_baseline": replace(
        ADVANCED,
        enable_query_rewriting=False, enable_routing=False, enable_multi_query=False,
        enable_reranking=False, enable_compression=False,
    ),
    "B_advanced": ADVANCED,
    "C_no_rewriting": replace(ADVANCED, enable_query_rewriting=False),
    "C_no_routing": replace(ADVANCED, enable_routing=False),
    "C_no_multi_query": replace(ADVANCED, enable_multi_query=False),
    "C_no_reranking": replace(ADVANCED, enable_reranking=False),
    "C_no_compression": replace(ADVANCED, enable_compression=False),
}

_CITATION = re.compile(r"\[S(\d+)\]")


# Retrieval metrics on the final context (labels: source + start_index) --

def relevant_keys(item) -> set:
    source = item.get("relevant_source")
    return {f"{source}:{index}" for index in item.get("relevant_start_indices", [])}


def ranked_keys(sources) -> list:
    return [f"{s['source']}:{s['start_index']}" for s in sources]


def retrieval_metrics(keys, relevant, k):
    if not relevant:
        return {}
    top = keys[:k]
    hits = [key in relevant for key in top]
    dcg = sum(1 / math.log2(rank + 1) for rank, hit in enumerate(hits, start=1) if hit)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    first = next((rank for rank, hit in enumerate(hits, start=1) if hit), None)
    return {
        "recall": len(set(top) & relevant) / len(relevant),
        "precision": sum(hits) / len(top) if top else 0.0,
        "mrr": 1 / first if first else 0.0,
        "ndcg": dcg / ideal if ideal else 0.0,
    }


def citation_valid(answer, source_count, abstained):
    if abstained:
        return None  # nothing to cite
    cited = {int(n) for n in _CITATION.findall(answer)}
    return bool(cited) and all(1 <= n <= source_count for n in cited)


def percentile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))]


def average(values):
    values = [v for v in values if v is not None]
    return round(mean(values), 3) if values else None


# RAGAS (optional) ---------------------------------------------------------

def make_ragas_scorer():
    from ragas.metrics.collections import AnswerRelevancy, ContextRecall, Faithfulness

    from app.evaluation.ragas_models import judge_embeddings, judge_llm

    faithfulness = Faithfulness(llm=judge_llm)
    relevancy = AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings)
    context_recall = ContextRecall(llm=judge_llm)

    async def score(item, output):
        question, answer = item["question"], output["answer"]
        contexts = output["retrieved_contexts"]
        if not item["answerable"] or output["abstained"] or not contexts:
            return {}
        return {
            "faithfulness": (await faithfulness.ascore(
                user_input=question, response=answer, retrieved_contexts=contexts)).value,
            "answer_relevancy": (await relevancy.ascore(
                user_input=question, response=answer)).value,
            "context_recall": (await context_recall.ascore(
                user_input=question, reference=item["reference_answer"],
                retrieved_contexts=contexts)).value,
        }

    return lambda item, output: asyncio.run(score(item, output))


# Run ----------------------------------------------------------------------

def build_service():
    """RAGGeneration with every component loaded, whatever .env enables;
    each experiment switches components off through its config."""

    from app.generation import RAGGeneration
    from app.retrieval.contextual_compression import ContextualCompressor
    from app.retrieval.query_rewriter import QueryRewriter
    from app.retrieval.query_router import QueryRouter
    from app.retrieval.retrieval_dispatcher import RetrievalDispatcher

    rag = RAGGeneration()
    rag.query_rewriter = rag.query_rewriter or QueryRewriter()
    rag.query_router = rag.query_router or QueryRouter()
    rag.dispatcher = rag.dispatcher or RetrievalDispatcher.from_hybrid(rag.reranker.retriever, ADVANCED)
    rag.compressor = rag.compressor or ContextualCompressor(model=rag.reranker.model)
    return rag


def run_experiment(rag, config, dataset, tenant_id, args, ragas_score):
    rows = {}
    # Whole passes over the dataset, so the same prompt is never sent
    # twice in a row: Ollama would answer a repeat from its prompt cache
    # and understate latency.
    for repeat in range(args.repeats):
        for item in dataset:
            started = time.perf_counter()
            output = rag.ask(item["question"], k=args.k, tenant_id=tenant_id, config=config)
            seconds = time.perf_counter() - started
            if repeat:
                rows[item["id"]]["latencies"].append(seconds)
                continue

            meta = output["retrieval_metadata"]
            llm_calls = meta["llm_calls"] + (1 if output["sources"] else 0)
            row = {
                "id": item["id"],
                "answerable": item["answerable"],
                "strategy": output["routing_strategy"] or "hybrid",
                "abstained": output["abstained"],
                "abstention_correct": output["abstained"] == (not item["answerable"]),
                "citation_valid": citation_valid(
                    output["answer"], len(output["sources"]), output["abstained"]
                ),
                "llm_calls": llm_calls,
                "context_characters": meta["context_characters"],
                "latencies": [seconds],
                **retrieval_metrics(ranked_keys(output["sources"]), relevant_keys(item), args.k),
            }
            if ragas_score:
                row.update(ragas_score(item, output))
            rows[item["id"]] = row
    return list(rows.values())


def summarize(rows, usd_per_llm_call):
    latencies = [s for row in rows for s in row["latencies"]]
    summary = {
        metric: average([row.get(metric) for row in rows])
        for metric in (
            "recall", "precision", "mrr", "ndcg",
            "faithfulness", "context_recall", "answer_relevancy",
            "context_characters", "llm_calls",
        )
    }
    summary["citation_validity"] = average([
        float(row["citation_valid"]) for row in rows if row["citation_valid"] is not None
    ])
    summary["abstention_accuracy"] = average([float(row["abstention_correct"]) for row in rows])
    summary["p50_seconds"] = round(median(latencies), 2)
    summary["p95_seconds"] = round(percentile(latencies, 0.95), 2)
    summary["cost_per_query_usd"] = round((summary["llm_calls"] or 0) * usd_per_llm_call, 6)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=1, help="timing runs per question")
    parser.add_argument("--ragas", action="store_true", help="also score with RAGAS (slow)")
    parser.add_argument("--only", nargs="*", help="experiment names to run")
    parser.add_argument("--usd-per-llm-call", type=float, default=0.0)
    args = parser.parse_args()

    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    tenant_id = get_evaluation_tenant_id()
    rag = build_service()
    ragas_score = make_ragas_scorer() if args.ragas else None

    # Warm-up: model loading must not count as latency.
    rag.ask(dataset[0]["question"], k=args.k, tenant_id=tenant_id, config=ADVANCED)

    results = {}
    for name, config in EXPERIMENTS.items():
        if args.only and name not in args.only:
            continue
        print(f"running {name} ...", flush=True)
        rows = run_experiment(rag, config, dataset, tenant_id, args, ragas_score)
        results[name] = {"summary": summarize(rows, args.usd_per_llm_call), "rows": rows}

    columns = [
        ("recall", "Recall@K"), ("precision", "Prec@K"), ("mrr", "MRR"), ("ndcg", "nDCG"),
        ("citation_validity", "Cite ok"), ("abstention_accuracy", "Abstain ok"),
        ("p50_seconds", "P50 s"), ("p95_seconds", "P95 s"), ("llm_calls", "LLM calls"),
    ]
    if args.ragas:
        columns[4:4] = [("faithfulness", "Faith"), ("context_recall", "CtxRec"),
                        ("answer_relevancy", "AnsRel")]

    print(f"\nK={args.k}, {len(dataset)} questions, {args.repeats} timing run(s) each")
    print(f"{'experiment':18}" + "".join(f"{label:>11}" for _, label in columns))
    for name, result in results.items():
        summary = result["summary"]
        print(f"{name:18}" + "".join(f"{str(summary[key]):>11}" for key, _ in columns))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({"k": args.k, "experiments": results}, indent=2), encoding="utf-8")
    print(f"\nWritten to {OUTPUT}")


if __name__ == "__main__":
    main()
