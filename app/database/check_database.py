
from sqlalchemy import text

from app.database.connection import SessionLocal
from app.database.repository import DocumentRepository


def check_database():

    with SessionLocal() as db:

        print("Testing PostgreSQL connection...")

        db.execute(text("SELECT 1"))

        print("PostgreSQL connection successful.")

        repository = DocumentRepository(db)

        documents = repository.list_documents()

        print("\nRegistered documents:", len(documents))

        for document in documents:
            print({
                "id": str(document.id),
                "filename": document.filename,
                "status": document.status,
                "version": document.current_version,
                "chunks": document.chunk_count,
            })


if __name__ == "__main__":
    check_database()
