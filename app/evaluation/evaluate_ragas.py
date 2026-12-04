
import asyncio
import csv
import json
import re

from pathlib import Path

from dotenv import load_dotenv

from app.generation import RAGGeneration
from app.evaluation.tenant import get_evaluation_tenant_id

from app.evaluation.ragas_models import (
    judge_llm,
    judge_embeddings
)

from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall
)

load_dotenv()

DATASET_PATH = Path(
    "app/evaluation/golden_dataset.json"
)

REPORT_DIR = Path("data/processed")

REFUSAL_MARKERS = [
    "cannot determine",
    "not specified",
    "not available",
    "insufficient information",
    "not enough information",
    "cannot identify"
]


def is_abstention(answer):

    text = answer.lower()

    return any(
        marker in text
        for marker in REFUSAL_MARKERS
    )


def validate_citations(answer, sources):

    used = set(
        re.findall(r"\[(S\d+)\]", answer)
    )

    available = {
        source["source_id"]
        for source in sources
    }

    return {
        "used_citations": sorted(used),
        "valid": bool(used) and used.issubset(available)
    }


async def evaluate():

    with open(DATASET_PATH, encoding="utf-8") as file:
        dataset = json.load(file)

    rag = RAGGeneration()

    # Initialize metrics
    faithfulness = Faithfulness(
        llm=judge_llm
    )

    answer_relevancy = AnswerRelevancy(
        llm=judge_llm,
        embeddings=judge_embeddings
    )

    context_precision = ContextPrecision(
        llm=judge_llm
    )

    context_recall = ContextRecall(
        llm=judge_llm
    )

    reports = []

    print("\nSTARTING RAGAS EVALUATION")

    for item in dataset:

        question = item["question"]

        print("\n" + "=" * 70)
        print("ID:", item["id"])
        print("QUESTION:", question)

        # Execute actual RAG application
        output = rag.ask(
            question,
            k=2,
            tenant_id=get_evaluation_tenant_id(),
        )

        answer = output["answer"]

        contexts = output["retrieved_contexts"]

        sources = output["sources"]

        print("\nGENERATED ANSWER:")
        print(answer)

        # Evaluate abstention for both answerable
        # and unanswerable questions
        abstained = is_abstention(answer)

        abstention_correct = (
            abstained == (not item["answerable"])
        )

        citation = validate_citations(
            answer,
            sources
        )

        report = {
            "id": item["id"],
            "question": question,
            "answer": answer,
            "answerable": item["answerable"],
            "faithfulness": None,
            "answer_relevancy": None,
            "context_precision": None,
            "context_recall": None,
            "abstained": abstained,
            "abstention_correct": abstention_correct,
            "citation_valid": citation["valid"],
            "used_citations": citation["used_citations"],
            "retrieved_contexts": contexts
        }

        if not item["answerable"]:

            print("\nUNANSWERABLE QUESTION")
            print("Abstained:", abstained)
            print("Abstention correct:", abstention_correct)

            reports.append(report)
            continue

        reference = item["reference_answer"]

        # 1. Faithfulness
        result = await faithfulness.ascore(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts
        )

        report["faithfulness"] = result.value

        # 2. Answer relevancy
        result = await answer_relevancy.ascore(
            user_input=question,
            response=answer
        )

        report["answer_relevancy"] = result.value

        # 3. Context precision
        result = await context_precision.ascore(
            user_input=question,
            reference=reference,
            retrieved_contexts=contexts
        )

        report["context_precision"] = result.value

        # 4. Context recall
        result = await context_recall.ascore(
            user_input=question,
            reference=reference,
            retrieved_contexts=contexts
        )

        report["context_recall"] = result.value

        reports.append(report)

        print("\nRAGAS METRICS:")

        print("Faithfulness:", report["faithfulness"])
        print("Answer relevancy:", report["answer_relevancy"])
        print("Context precision:", report["context_precision"])
        print("Context recall:", report["context_recall"])
        print("Citation valid:", report["citation_valid"])

    # Export reports
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    json_path = REPORT_DIR / "ragas_report.json"

    csv_path = REPORT_DIR / "ragas_report.csv"

    with open(json_path, "w", encoding="utf-8") as file:

        json.dump(
            reports,
            file,
            indent=4,
            ensure_ascii=False
        )

    csv_fields = [
        "id",
        "question",
        "answer",
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "abstention_correct",
        "citation_valid"
    ]

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=csv_fields
        )

        writer.writeheader()

        for report in reports:
            writer.writerow({
                key: report.get(key)
                for key in csv_fields
            })

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETED")

    print("JSON report:", json_path)
    print("CSV report:", csv_path)


if __name__ == "__main__":

    asyncio.run(evaluate())
