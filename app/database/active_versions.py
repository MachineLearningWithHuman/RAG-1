import uuid

from sqlalchemy import select

from app.database.connection import SessionLocal
from app.database.models import Document


def get_active_document_versions(tenant_id: str) -> list[dict]:
    """Active (indexed) document versions for one tenant only."""

    db = SessionLocal()

    try:
        rows = db.execute(
            select(
                Document.id,
                Document.current_version,
            ).where(
                Document.tenant_id == uuid.UUID(str(tenant_id)),
                Document.status == "indexed",
                Document.current_version > 0,
            )
        ).all()

        return [
            {
                "document_id": str(row.id),
                "version": int(row.current_version),
            }
            for row in rows
        ]

    finally:
        db.close()