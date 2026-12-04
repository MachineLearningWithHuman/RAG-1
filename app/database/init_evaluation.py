
from app.database.connection import Base, engine
from app.database.evaluation_models import RAGEvaluationRun


def initialize():
    Base.metadata.create_all(
        bind=engine,
        tables=[RAGEvaluationRun.__table__],
    )

    print("RAG evaluation table initialized.")


if __name__ == "__main__":
    initialize()
