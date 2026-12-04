
# import hashlib
# import uuid
# from pathlib import Path

# from sqlalchemy import func, select

# from app.database.connection import SessionLocal
# from app.database.models import Document, DocumentVersion
# from app.database.repository import DocumentRepository
# from app.ingestion import ingest_file


# class DocumentIngestionService:

#     def ingest(self, file_path: Path) -> dict:

#         file_path = Path(file_path)

#         if not file_path.exists():
#             raise FileNotFoundError(str(file_path))

#         filename = file_path.name
#         file_type = file_path.suffix.lower().lstrip(".")

#         content_hash = hashlib.sha256(
#             file_path.read_bytes()
#         ).hexdigest()

#         db = SessionLocal()
#         document = None
#         version = None
#         is_new_document = False

#         try:
#             repository = DocumentRepository(db)

#             # 1. Find document by filename
#             document = repository.get_document_by_filename(
#                 filename
#             )

#             if document is None:
#                 document = Document(
#                     filename=filename,
#                     document_hash=content_hash,
#                     file_type=file_type,
#                     current_version=0,
#                     status="processing",
#                     chunk_count=0,
#                 )

#                 db.add(document)
#                 db.flush()
#                 is_new_document = True

#             # 2. Detect identical content
#             if (
#                 document.document_hash == content_hash
#                 and document.status == "indexed"
#             ):
#                 return {
#                     "status": "already_indexed",
#                     "document_id": str(document.id),
#                     "filename": filename,
#                     "message": "Identical document already indexed.",
#                 }

#             # 3. Create a pending version
#             # Use the highest existing version, not current_version:
#             # failed attempts leave version rows behind without
#             # advancing current_version, so current_version + 1
#             # would collide with uq_document_version on retry.
#             next_version = (db.scalar(
#                 select(func.max(DocumentVersion.version))
#                 .where(DocumentVersion.document_id == document.id)
#             ) or 0) + 1

#             version = DocumentVersion(
#                 document_id=document.id,
#                 version=next_version,
#                 document_hash=content_hash,
#                 chunk_count=0,
#                 status="processing",
#             )

#             db.add(version)
#             db.commit()

#             document_id = str(document.id)

#             # 4. Index in Qdrant
#             result = ingest_file(
#                 file_path=file_path,
#                 document_id=document_id,
#                 version=next_version,
#             )

#             # 5. Activate version only after indexing succeeds
#             document = db.get(Document, document.id)
#             version = db.scalar(
#                 select(DocumentVersion).where(
#                     DocumentVersion.document_id == document.id,
#                     DocumentVersion.version == next_version,
#                 )
#             )

#             document.document_hash = content_hash
#             document.current_version = next_version
#             document.status = "indexed"
#             document.chunk_count = result["chunks_created"]
#             document.error_message = None

#             version.status = "indexed"
#             version.chunk_count = result["chunks_created"]
#             version.error_message = None

#             db.commit()

#             return {
#                 **result,
#                 "document_id": document_id,
#                 "version": next_version,
#                 "status": "indexed",
#             }

#         except Exception as exc:

#             db.rollback()

#             # Record failure without activating the new version.
#             if document is not None:
#                 try:
#                     document = db.get(Document, document.id)

#                     if document is not None:
#                         document.status = "failed"
#                         document.error_message = str(exc)[:2000]

#                         if version is not None:
#                             version_record = db.scalar(
#                                 select(DocumentVersion).where(
#                                     DocumentVersion.document_id == document.id,
#                                     DocumentVersion.version == version.version,
#                                 )
#                             )

#                             if version_record is not None:
#                                 version_record.status = "failed"
#                                 version_record.error_message = str(exc)[:2000]

#                         db.commit()

#                 except Exception:
#                     db.rollback()

#             raise

#         finally:
#             db.close()




import hashlib
import logging
import uuid
from pathlib import Path

from sqlalchemy import func, select

from qdrant_client.models import (
    Filter,
    FieldCondition,
    FilterSelector,
    MatchValue,
)

from app.core.storage import (
    delete_version_file,
    from_relative,
    save_version_file,
    to_relative,
)
from app.database.connection import SessionLocal
from app.database.models import Document, DocumentVersion
from app.ingestion import (
    COLLECTION_NAME,
    client as qdrant_client,
    ingest_file,
)

logger = logging.getLogger(__name__)


class NonRetryableIngestionError(ValueError):
    """The input itself is unusable; retrying cannot succeed."""


class JobOwnershipLost(RuntimeError):
    """The worker's lease expired or the job was taken over.

    The worker must stop: it may not activate the version, mark it
    failed or delete its Qdrant points (another worker may be writing
    the same deterministic point IDs right now).
    """


class DocumentIngestionService:
    """One ingestion implementation, in two phases.

    register_upload() runs in the API request: it saves the file and
    records a pending document version. index_version() runs in the
    worker: it embeds, writes to Qdrant and activates the version.
    ingest() runs both in sequence for synchronous callers.
    """

    def _cleanup_qdrant_version(
        self,
        document_id: str,
        version: int,
    ) -> None:
        """Remove points belonging only to one version."""

        qdrant_client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="metadata.document_id",
                            match=MatchValue(value=document_id),
                        ),
                        FieldCondition(
                            key="metadata.document_version",
                            match=MatchValue(value=version),
                        ),
                    ]
                )
            ),
            wait=True,
        )

    # ------------------------------------------------------------
    # Phase 1: register (API request)
    # ------------------------------------------------------------

    def register_upload(
        self,
        db,
        content: bytes,
        filename: str,
        tenant_id,
        owner_user_id,
    ) -> dict:
        """Save the upload and add a pending version, in `db`.

        Flushes but does not commit: the caller commits (together with
        the ingestion job) and, on failure, rolls back and deletes
        result["saved_path"]. The file is on disk before any commit,
        so a committed version always has its file.
        """

        tenant_id = uuid.UUID(str(tenant_id))
        owner_user_id = uuid.UUID(str(owner_user_id))
        filename = Path(filename or "").name

        if not content:
            raise NonRetryableIngestionError("The uploaded file is empty.")

        file_type = Path(filename).suffix.lower().lstrip(".")
        content_hash = hashlib.sha256(content).hexdigest()

        # 1. Find or create the logical document, scoped to the
        # tenant, locked so concurrent uploads get distinct versions.
        document = db.scalar(
            select(Document)
            .where(
                Document.filename == filename,
                Document.tenant_id == tenant_id,
            )
            .with_for_update()
        )

        if document is None:
            document = Document(
                tenant_id=tenant_id,
                owner_user_id=owner_user_id,
                filename=filename,
                document_hash=content_hash,
                file_type=file_type,
                current_version=0,
                status="pending",
                chunk_count=0,
            )
            db.add(document)
            db.flush()

        # 2. Identical content already active: nothing to do.
        if (
            document.document_hash == content_hash
            and document.status == "indexed"
        ):
            return {
                "status": "already_indexed",
                "document_id": str(document.id),
                "filename": filename,
                "version": document.current_version,
                "saved_path": None,
            }

        # 3. Next version number (max + 1 survives failed attempts).
        highest_version = db.scalar(
            select(func.max(DocumentVersion.version)).where(
                DocumentVersion.document_id == document.id
            )
        ) or 0
        next_version = highest_version + 1

        saved_path = save_version_file(
            tenant_id, document.id, next_version, filename, content
        )

        db.add(
            DocumentVersion(
                document_id=document.id,
                version=next_version,
                document_hash=content_hash,
                chunk_count=0,
                status="pending",
                storage_path=to_relative(saved_path),
            )
        )
        db.flush()

        return {
            "status": "pending",
            "document_id": str(document.id),
            "filename": filename,
            "version": next_version,
            "saved_path": saved_path,
        }

    # ------------------------------------------------------------
    # Phase 2: index (worker)
    # ------------------------------------------------------------

    def index_version(
        self,
        document_id,
        version: int,
        owner_user_id,
        *,
        fence=None,
    ) -> dict:
        """Embed and index one stored version, then activate it.

        No database transaction is open while embeddings are
        generated: state is committed before ingest_file() runs.
        Raises NonRetryableIngestionError for unusable input.

        fence (worker only) protects against a stale worker:
          fence.check(db) -> bool   lock the job row, confirm ownership
          fence.complete(db)        same, and mark the job completed
        The version is activated in the same transaction as
        fence.complete(), so activation and job completion happen
        together or not at all. Raises JobOwnershipLost if ownership
        is gone.
        """

        document_uuid = uuid.UUID(str(document_id))
        document_id = str(document_uuid)
        db = SessionLocal()
        indexing_started = False

        try:
            document = db.get(Document, document_uuid)
            if document is None:
                raise NonRetryableIngestionError(
                    "The document no longer exists."
                )

            version_record = db.scalar(
                select(DocumentVersion).where(
                    DocumentVersion.document_id == document_uuid,
                    DocumentVersion.version == version,
                )
            )
            if version_record is None or not version_record.storage_path:
                raise NonRetryableIngestionError(
                    "The document version has no stored file."
                )

            file_path = from_relative(version_record.storage_path)
            if not file_path.is_file():
                raise NonRetryableIngestionError(
                    "The stored file for this version is missing."
                )

            # Tenant comes from the database record (set from the
            # uploader's token), never from the file.
            tenant_id = str(document.tenant_id)

            if fence is not None and not fence.check(db):
                raise JobOwnershipLost("Lost the job before indexing")

            version_record.status = "processing"
            version_record.error_message = None
            if document.current_version == 0:
                document.status = "processing"

            # Commit (ends the transaction) before the slow part.
            db.commit()

            indexing_started = True
            try:
                result = ingest_file(
                    file_path=file_path,
                    document_id=document_id,
                    version=version,
                    tenant_id=tenant_id,
                    owner_user_id=str(owner_user_id),
                )
            except ValueError as exc:
                # Unsupported type, no extractable text, zero chunks.
                raise NonRetryableIngestionError(str(exc)) from exc

            # Activate under a row lock so two versions finishing at
            # the same time cannot both become current.
            document = db.scalar(
                select(Document)
                .where(Document.id == document_uuid)
                .with_for_update()
            )
            if document is None:
                raise NonRetryableIngestionError(
                    "The document was deleted during processing."
                )

            version_record = db.scalar(
                select(DocumentVersion).where(
                    DocumentVersion.document_id == document_uuid,
                    DocumentVersion.version == version,
                )
            )
            version_record.chunk_count = result["chunks_created"]
            version_record.error_message = None

            # Fencing: only the current owner may activate, and the job
            # is completed in this same transaction.
            if fence is not None:
                fence.complete(db)

            # Never replace a newer active version with an older one.
            activated = version > document.current_version

            if activated:
                version_record.status = "indexed"
                document.document_hash = version_record.document_hash
                document.file_type = file_path.suffix.lower().lstrip(".")
                document.current_version = version
                document.status = "indexed"
                document.chunk_count = result["chunks_created"]
                document.error_message = None
            else:
                version_record.status = "superseded"

            db.commit()

            if not activated:
                self._cleanup_qdrant_version(document_id, version)

            return {
                **result,
                "document_id": document_id,
                "version": version,
                "status": "indexed" if activated else "superseded",
            }

        except Exception as exc:

            db.rollback()

            if isinstance(exc, JobOwnershipLost):
                raise

            # A worker that no longer owns the job must not touch the
            # version: the new owner may be indexing it right now.
            if fence is not None:
                try:
                    still_owner = fence.check(db)
                    db.rollback()  # release the job-row lock
                except Exception:
                    db.rollback()
                    still_owner = False
                if not still_owner:
                    raise JobOwnershipLost(
                        "Lost the job while indexing"
                    ) from exc

            # Remove any partially indexed points of this version.
            if indexing_started:
                try:
                    self._cleanup_qdrant_version(document_id, version)
                except Exception:
                    logger.exception(
                        "Failed to clean up Qdrant version %s "
                        "for document %s",
                        version,
                        document_id,
                    )

            # Record the failure without deactivating an older
            # successfully indexed version.
            try:
                document = db.get(Document, document_uuid)
                if document is not None:
                    failed_version = db.scalar(
                        select(DocumentVersion).where(
                            DocumentVersion.document_id == document_uuid,
                            DocumentVersion.version == version,
                        )
                    )
                    if failed_version is not None:
                        failed_version.status = "failed"
                        failed_version.error_message = str(exc)[:2000]

                    if document.current_version > 0:
                        document.status = "indexed"
                    else:
                        document.status = "failed"
                        document.error_message = str(exc)[:2000]

                    db.commit()

            except Exception:
                db.rollback()
                logger.exception(
                    "Could not persist ingestion failure state"
                )

            raise

        finally:
            db.close()

    # ------------------------------------------------------------
    # Both phases, synchronously
    # ------------------------------------------------------------

    def ingest(
        self,
        file_path: Path,
        tenant_id: uuid.UUID,
        owner_user_id: uuid.UUID,
    ) -> dict:

        file_path = Path(file_path)
        if not file_path.exists() or not file_path.is_file():
            raise FileNotFoundError(str(file_path))

        db = SessionLocal()
        registered = None

        try:
            registered = self.register_upload(
                db,
                file_path.read_bytes(),
                file_path.name,
                tenant_id,
                owner_user_id,
            )
            db.commit()
        except Exception:
            db.rollback()
            if registered and registered["saved_path"]:
                delete_version_file(registered["saved_path"])
            raise
        finally:
            db.close()

        if registered["status"] == "already_indexed":
            registered.pop("saved_path")
            return registered

        return self.index_version(
            registered["document_id"],
            registered["version"],
            owner_user_id,
        )
