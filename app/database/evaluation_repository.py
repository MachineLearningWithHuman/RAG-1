
from app.database.connection import SessionLocal
from app.database.evaluation_models import RAGEvaluationRun


class EvaluationRepository:

    def save_run(
        self,
        metrics: dict,
        gate_result,
        dataset_version: str,
        model_name: str,
        embedding_model: str,
        prompt_version: str,
        evaluated_questions: int,
    ) -> int:

        db = SessionLocal()

        try:
            record = RAGEvaluationRun(
                dataset_version=dataset_version,
                model_name=model_name,
                embedding_model=embedding_model,
                prompt_version=prompt_version,

                faithfulness=metrics.get("faithfulness"),
                answer_relevancy=metrics.get("answer_relevancy"),
                context_precision=metrics.get("context_precision"),
                context_recall=metrics.get("context_recall"),
                citation_validity=metrics.get("citation_validity"),
                abstention_correctness=metrics.get(
                    "abstention_correctness"
                ),

                quality_gate_passed=gate_result.passed,
                quality_gate_failures=gate_result.failures,
                evaluated_questions=evaluated_questions,
            )

            db.add(record)
            db.commit()
            db.refresh(record)

            return record.id

        except Exception:
            db.rollback()
            raise

        finally:
            db.close()
