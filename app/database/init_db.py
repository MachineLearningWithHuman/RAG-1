
from sqlalchemy import text

from app.database.connection import Base, engine
from app.database.models import Document, DocumentVersion


def initialize_database():

    print("Connecting to PostgreSQL...")

    with engine.connect() as connection:
        result = connection.execute(
            text("SELECT version();")
        )
        print(result.scalar())

    print("\nCreating database tables...")

    Base.metadata.create_all(bind=engine)

    print("\nDatabase initialized successfully.")

    print("Tables:")
    print("- documents")
    print("- document_versions")


if __name__ == "__main__":
    initialize_database()
