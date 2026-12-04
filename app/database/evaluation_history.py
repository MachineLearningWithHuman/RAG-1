
from sqlalchemy import select, desc

from app.database.connection import SessionLocal
from app.database.evaluation_models import RAGEvaluationRun


def get_evaluation_history(limit: int = 50):
    db = SessionLocal()

    try:
        records = db.scalars(
            select(RAGEvaluationRun)
            .order_by(desc(RAGEvaluationRun.created_at))
            .limit(limit)
        ).all()

        return [
            {
                "id": row.id,
                "dataset_version": row.dataset_version,
                "model_name": row.model_name,
                "embedding_model": row.embedding_model,
                "prompt_version": row.prompt_version,
                "faithfulness": row.faithfulness,
                "answer_relevancy": row.answer_relevancy,
                "context_precision": row.context_precision,
                "context_recall": row.context_recall,
                "citation_validity": row.citation_validity,
                "abstention_correctness": row.abstention_correctness,
                "quality_gate_passed": row.quality_gate_passed,
                "quality_gate_failures": row.quality_gate_failures,
                "evaluated_questions": row.evaluated_questions,
                "created_at": row.created_at.isoformat(),
            }
            for row in records
        ]

    finally:
        db.close()



from app.database.evaluation_repository import EvaluationRepository
from app.evaluation.quality_gate import evaluate_quality_gate

metrics = {
    "faithfulness": 0.95,
    "answer_relevancy": 0.91,
    "context_precision": 0.90,
    "context_recall": 0.92,
    "citation_validity": 1.0,
    "abstention_correctness": 1.0,
}

gate = evaluate_quality_gate(metrics)

repository = EvaluationRepository()

run_id = repository.save_run(
    metrics=metrics,
    gate_result=gate,
    dataset_version="rag-eval-v1",
    model_name="llama3.1:8b",
    embedding_model="nomic-embed-text",
    prompt_version="prompt-v1",
    evaluated_questions=5,
)

print("Saved evaluation run:", run_id)
print("Quality gate:", gate.passed)