"""Metadata-filtered retrieval: restrict a search to one named document.

"Find the evaluation metrics in rag_sample.txt" searches only that
document. The filename in the question is untrusted input, so it is
never put into a Qdrant filter directly:

1. The filename is looked up in PostgreSQL, scoped to the
   authenticated tenant, among indexed documents only.
2. The Qdrant filter then matches the validated document_id and its
   active version (payload paths metadata.document_id and
   metadata.document_version), ANDed with metadata.tenant_id.

A filename that is unknown, not indexed, or another tenant's document
resolves to nothing, and those cases are indistinguishable to the
caller.
"""

import re
import uuid
from dataclasses import dataclass

from qdrant_client import models
from sqlalchemy import func, select

from app.database.connection import SessionLocal
from app.database.models import Document

SUPPORTED_EXTENSIONS = ("pdf", "txt", "docx", "csv")

_EXT = "|".join(SUPPORTED_EXTENSIONS)
# Quoted, may contain spaces: "Q3 report.pdf"
_QUOTED_FILENAME = re.compile(
    rf"[\"'`]([^\"'`\n/\\]{{1,255}}\.(?:{_EXT}))[\"'`]", re.IGNORECASE
)
# Bare: rag_sample.txt (also the last part of reports/rag_sample.txt)
_BARE_FILENAME = re.compile(rf"(?<![\w.-])([\w.-]{{1,255}}\.(?:{_EXT}))\b", re.IGNORECASE)


@dataclass(frozen=True)
class ResolvedDocument:
    document_id: str
    version: int
    filename: str


def extract_document_reference(question: str) -> str | None:
    """The filename a question names, or None.

    A name with spaces must be quoted ("Q3 report.pdf"). For a path,
    only the last component is kept: reports/q3.pdf -> q3.pdf.
    """

    match = _QUOTED_FILENAME.search(question) or _BARE_FILENAME.search(question)
    return match.group(1).strip() if match else None


def resolve_tenant_document(tenant_id: str, filename: str) -> ResolvedDocument | None:
    """Find an indexed document by filename, in this tenant only.

    Exact match first; otherwise a case-insensitive match, used only
    when it is unambiguous.
    """

    tenant_uuid = uuid.UUID(str(tenant_id))
    base = select(Document.id, Document.current_version, Document.filename).where(
        Document.tenant_id == tenant_uuid,
        Document.status == "indexed",
        Document.current_version > 0,
    )

    with SessionLocal() as db:
        row = db.execute(base.where(Document.filename == filename)).first()
        if row is None:
            rows = db.execute(
                base.where(func.lower(Document.filename) == filename.lower()).limit(2)
            ).all()
            row = rows[0] if len(rows) == 1 else None

    if row is None:
        return None

    return ResolvedDocument(
        document_id=str(row.id),
        version=int(row.current_version),
        filename=row.filename,
    )


def build_document_filter(tenant_id: str, document: ResolvedDocument) -> models.Filter:
    """Qdrant filter for one tenant's validated document and version."""

    return models.Filter(
        must=[
            models.FieldCondition(
                key="metadata.tenant_id",
                match=models.MatchValue(value=str(uuid.UUID(str(tenant_id)))),
            ),
            models.FieldCondition(
                key="metadata.document_id",
                match=models.MatchValue(value=document.document_id),
            ),
            models.FieldCondition(
                key="metadata.document_version",
                match=models.MatchValue(value=document.version),
            ),
        ]
    )
