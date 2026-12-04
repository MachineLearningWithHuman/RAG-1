
from app.database.connection import Base, engine
from app.database.feedback_models import RAGFeedback


def initialize_feedback_table():
    Base.metadata.create_all(
        bind=engine,
        tables=[RAGFeedback.__table__],
    )

    print("RAG feedback table initialized successfully.")


if __name__ == "__main__":
    initialize_feedback_table()
