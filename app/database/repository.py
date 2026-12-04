
import uuid

from sqlalchemy import select, desc
from sqlalchemy.orm import Session

from app.database.models import Document, DocumentVersion


class DocumentRepository:

    def __init__(self, db: Session):
        self.db = db

    # --------------------------------------------------
    # Document creation
    # --------------------------------------------------

    def create_document(
        self,
        filename: str,
        document_hash: str,
        file_type: str,
    ) -> Document:

        document = Document(
            filename=filename,
            document_hash=document_hash,
            file_type=file_type,
            current_version=1,
            status="processing",
            chunk_count=0,
        )

        self.db.add(document)
        self.db.flush()

        version = DocumentVersion(
            document_id=document.id,
            version=1,
            document_hash=document_hash,
            chunk_count=0,
            status="processing",
        )

        self.db.add(version)
        self.db.commit()
        self.db.refresh(document)

        return document

    # --------------------------------------------------
    # Lookup by content hash
    # --------------------------------------------------

    def get_document_by_hash(
        self,
        document_hash: str,
    ):

        statement = (
            select(Document)
            .where(Document.document_hash == document_hash)
            .order_by(desc(Document.created_at))
        )

        return self.db.scalars(statement).first()

    # --------------------------------------------------
    # Lookup by document ID
    # --------------------------------------------------

    def get_document(
        self,
        document_id: uuid.UUID,
    ):

        return self.db.get(Document, document_id)

    # --------------------------------------------------
    # Create a new version
    # --------------------------------------------------

    def create_document_version(
        self,
        document: Document,
        document_hash: str,
    ) -> DocumentVersion:

        next_version = document.current_version + 1

        version = DocumentVersion(
            document_id=document.id,
            version=next_version,
            document_hash=document_hash,
            chunk_count=0,
            status="processing",
        )

        document.current_version = next_version
        document.document_hash = document_hash
        document.status = "processing"
        document.error_message = None

        self.db.add(version)
        self.db.commit()
        self.db.refresh(version)

        return version

    # --------------------------------------------------
    # Update ingestion status
    # --------------------------------------------------

    def update_ingestion_status(
        self,
        document_id: uuid.UUID,
        status: str,
        chunk_count: int = 0,
        error_message: str | None = None,
        version: int | None = None,
    ):

        document = self.get_document(document_id)

        if not document:
            raise ValueError("Document not found.")

        document.status = status
        document.error_message = error_message

        if status == "indexed":
            document.chunk_count = chunk_count

        if version is None:
            version = document.current_version

        statement = select(DocumentVersion).where(
            DocumentVersion.document_id == document_id,
            DocumentVersion.version == version,
        )

        version_record = self.db.scalars(statement).first()

        if version_record:
            version_record.status = status
            version_record.chunk_count = chunk_count
            version_record.error_message = error_message

        self.db.commit()
        self.db.refresh(document)

        return document

    # --------------------------------------------------
    # List documents
    # --------------------------------------------------

    def list_documents(self):

        statement = (
            select(Document)
            .order_by(desc(Document.created_at))
        )

        return list(self.db.scalars(statement).all())

    # --------------------------------------------------
    # Get document versions
    # --------------------------------------------------

    def get_document_versions(
        self,
        document_id: uuid.UUID,
    ):

        statement = (
            select(DocumentVersion)
            .where(
                DocumentVersion.document_id == document_id
            )
            .order_by(desc(DocumentVersion.version))
        )

        return list(self.db.scalars(statement).all())

    # --------------------------------------------------
    # Delete document record
    # --------------------------------------------------

    def delete_document_record(
        self,
        document_id: uuid.UUID,
    ):

        document = self.get_document(document_id)

        if not document:
            return False

        self.db.delete(document)
        self.db.commit()

        return True
    
    
    
    def get_document_by_filename(
        self,
        filename: str,
        tenant_id: uuid.UUID,
    ):
        # Tenant-scoped: two tenants may upload the same filename
        # without sharing a document record.
        statement = (
            select(Document)
            .where(
                Document.filename == filename,
                Document.tenant_id == tenant_id,
            )
            .order_by(desc(Document.created_at))
        )
        return self.db.scalars(statement).first()

    def mark_version_indexed(
        self,
        document_id,
        version: int,
        document_hash: str,
        chunk_count: int,
    ):
        document = self.get_document(document_id)

        if not document:
            raise ValueError("Document not found.")

        statement = select(DocumentVersion).where(
            DocumentVersion.document_id == document_id,
            DocumentVersion.version == version,
        )
        version_record = self.db.scalars(statement).first()

        if not version_record:
            raise ValueError("Document version not found.")

        version_record.status = "indexed"
        version_record.chunk_count = chunk_count
        version_record.error_message = None

        document.document_hash = document_hash
        document.current_version = version
        document.status = "indexed"
        document.chunk_count = chunk_count
        document.error_message = None

        self.db.commit()
        self.db.refresh(document)

        return document

    def get_active_document_versions(self):
        statement = select(Document).where(
            Document.status == "indexed"
        )

        documents = self.db.scalars(statement).all()

        return [
            {
                "document_id": str(document.id),
                "version": document.current_version,
            }
            for document in documents
        ]