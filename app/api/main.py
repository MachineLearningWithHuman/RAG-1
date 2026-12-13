
# import logging
# import asyncio
from functools import lru_cache
# from typing import Any

# from fastapi import FastAPI, HTTPException
# from pydantic import BaseModel, Field

# from app.generation import RAGGeneration


# # -------------------------------------------------------------------
# # Logging
# # -------------------------------------------------------------------

# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)


# # -------------------------------------------------------------------
# # API schemas
# # -------------------------------------------------------------------

# class QueryRequest(BaseModel):
#     question: str = Field(
#         ...,
#         min_length=3,
#         max_length=2000,
#         description="Question to ask the RAG system",
#     )
#     top_k: int = Field(
#         default=3,
#         ge=1,
#         le=10,
#         description="Number of chunks to retrieve",
#     )


# class QueryResponse(BaseModel):
#     answer: str
#     sources: list[dict[str, Any]]
#     retrieved_contexts: list[str]
#     retrieval_method: str
#     candidates_retrieved: int
#     final_context_count: int



# # class QueryResponse(BaseModel):
# #     answer: str
# #     sources: list[dict[str, Any]]
# #     retrieved_contexts: list[str]


# class HealthResponse(BaseModel):
#     status: str
#     service: str


# # -------------------------------------------------------------------
# # RAG service
# # -------------------------------------------------------------------

# @lru_cache(maxsize=1)
# def get_rag_service() -> RAGGeneration:
#     """
#     Create one RAG service instance and reuse it across API requests.
#     """
#     logger.info("Initializing RAG generation service...")
#     return RAGGeneration()


# # -------------------------------------------------------------------
# # FastAPI application
# # -------------------------------------------------------------------

# app = FastAPI(
#     title="Enterprise RAG API",
#     description="Retrieval-Augmented Generation API using LangChain, Qdrant and Ollama.",
#     version="1.0.0",
# )


# @app.get("/health", response_model=HealthResponse)
# def health():
#     """
#     Basic API process health check.
#     This does not verify Qdrant or Ollama connectivity.
#     """
#     return {
#         "status": "healthy",
#         "service": "enterprise-rag-api",
#     }


# @app.post("/query", response_model=QueryResponse)
# def query_rag(request: QueryRequest):
#     """
#     Execute a RAG query and return the generated answer and sources.
#     """
#     try:
#         rag = get_rag_service()

#         result = rag.ask(
#             question=request.question,
#             k=request.top_k,
#         )

#         # return QueryResponse(
#         #     answer=result.get("answer", ""),
#         #     sources=result.get("sources", []),
#         #     retrieved_contexts=result.get("retrieved_contexts", []),
#         # )
        
#         return QueryResponse(
#                 answer=result.get("answer", ""),
#                 sources=result.get("sources", []),
#                 retrieved_contexts=result.get("retrieved_contexts", []),
#                 retrieval_method=result.get("retrieval_method", "unknown"),
#                 candidates_retrieved=result.get("candidates_retrieved", 0),
#                 final_context_count=result.get("final_context_count", 0),
#             )

#     except Exception:
#         logger.exception("RAG query failed")
#         raise HTTPException(
#             status_code=500,
#             detail="The RAG query could not be completed.",
#         )


from app.database.feedback_analytics import get_feedback_analytics
from app.api.feedback_analytics_schemas import (
    FeedbackAnalyticsResponse,
)
from slowapi.errors import RateLimitExceeded
from fastapi.middleware.cors import CORSMiddleware
from app.security.audit import client_ip, record_audit_event
from app.api.audit_routes import router as audit_router
from app.api.user_routes import router as user_router
from app.security.headers import SecurityHeadersMiddleware
from app.security.file_validation import (
    FileTooLargeError,
    MAX_FILE_SIZE as UPLOAD_MAX_FILE_SIZE,
    validate_upload,
)
from slowapi import _rate_limit_exceeded_handler
from app.security.rate_limit import limiter

from app.database.connection import SessionLocal
from app.database.feedback_models import RAGFeedback
from app.api.feedback_schemas import (
    FeedbackRequest,
    FeedbackResponse,
)
import logging
import os
import tempfile
import asyncio
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel, Field

from qdrant_client.models import (
    Filter,
    FieldCondition,
    MatchValue,
    FilterSelector,
)
import logging
import time
import uuid

from fastapi import Request
from app.security.rate_limit import limiter

from app.database.ingestion_service import DocumentIngestionService
from app.database.job_repository import (
    create_job,
    find_job_by_idempotency_key,
    get_job,
)
import hashlib
import re
from fastapi import Header
from sqlalchemy.exc import IntegrityError
from app.core.storage import delete_document_files, delete_version_file
from fastapi import status
from fastapi.responses import JSONResponse
from app.database.models import Document
from sqlalchemy import select
from app.generation import RAGGeneration
from app.ingestion import client as shared_qdrant_client
from app.ingestion import ingest_file

from app.api.auth_routes import router as auth_router
from fastapi import Depends


from app.api.exception_handlers import register_exception_handlers
from app.core.config import settings
from app.core.deadline import request_deadline
from app.core.dependency_checks import READINESS_DEPENDENCIES, refresh_if_stale
from app.core.dependency_status import dependency_registry
from app.core.exceptions import DependencyUnavailable


from app.security.permissions import (
    require_admin,
    require_editor,
    require_viewer,
    require_rag_access,
)
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

COLLECTION_NAME = os.getenv(
    "QDRANT_HYBRID_COLLECTION",
    "enterprise_knowledge_hybrid",
)

MAX_FILE_SIZE = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".csv"}


# ---------------------------------------------------------
# Qdrant client
# ---------------------------------------------------------

def get_qdrant_client():
    # Reuse the shared client (configured with settings.QDRANT_URL and
    # settings.QDRANT_TIMEOUT_SECONDS) instead of opening a second one.
    return shared_qdrant_client


def document_filter(document_id: str, tenant_id: str) -> Filter:
    """Qdrant filter for one document's chunks, always tenant-scoped."""
    return Filter(
        must=[
            FieldCondition(
                key="metadata.document_id",
                match=MatchValue(value=str(document_id)),
            ),
            FieldCondition(
                key="metadata.tenant_id",
                match=MatchValue(value=str(tenant_id)),
            ),
        ]
    )


def get_tenant_document(
    db,
    document_id: str,
    tenant_id: str,
    user_id: str | None = None,
    ip_address: str | None = None,
) -> Document:
    """Load a document only if it belongs to the caller's tenant.

    Unknown IDs, malformed IDs and other tenants' documents all
    return the same 404, so callers cannot probe for documents
    that exist in another tenant. A cross-tenant attempt is still
    recorded as security.tenant_access_denied.
    """
    not_found = HTTPException(
        status_code=404,
        detail="Document not found",
    )

    try:
        document_uuid = uuid.UUID(str(document_id))
    except ValueError:
        raise not_found

    document = db.scalar(
        select(Document).where(
            Document.id == document_uuid,
            Document.tenant_id == uuid.UUID(str(tenant_id)),
        )
    )

    if document is None:
        # Does it exist in another tenant? Recorded for monitoring
        # only; the response stays an indistinguishable 404.
        exists_elsewhere = db.scalar(
            select(Document.id).where(Document.id == document_uuid)
        ) is not None

        if exists_elsewhere:
            record_audit_event(
                event_type="security.tenant_access_denied",
                outcome="denied",
                tenant_id=tenant_id,
                user_id=user_id,
                resource_type="document",
                resource_id=str(document_uuid),
                ip_address=ip_address,
            )

        raise not_found

    return document


# ---------------------------------------------------------
# RAG service
# ---------------------------------------------------------

@lru_cache(maxsize=1)
def get_rag_service() -> RAGGeneration:
    logger.info("Initializing RAG generation service...")
    return RAGGeneration()


# ---------------------------------------------------------
# API schemas
# ---------------------------------------------------------

class ConversationTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=4000)


class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=2000,
    )
    top_k: int = Field(default=3, ge=1, le=10)
    # Recent turns of this conversation, oldest first. Used only to
    # rewrite a follow-up ("what about its accuracy?") into a standalone
    # search query; the answer is still generated from `question`.
    conversation_history: list[ConversationTurn] = Field(
        default_factory=list, max_length=12
    )


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict[str, Any]]
    # Chunk text the answer was generated from (PII-redacted). Returned
    # to admins only; empty for editors and viewers.
    retrieved_contexts: list[str]
    retrieval_method: str
    # True when the reranker failed and the hybrid ranking was used.
    fallback_used: bool = False
    # True when retrieval searched with an LLM-rewritten query. The
    # answer is always generated from the original question.
    query_rewritten: bool = False
    # Retrieval strategy used when query routing is enabled, else None.
    routing_strategy: str | None = None
    # True when the answer is the abstention ("I cannot determine ...")
    # or the refusal to share personal information.
    abstained: bool = False
    # True when personal information was redacted from the answer.
    pii_redacted: bool = False
    candidates_retrieved: int
    final_context_count: int


class HealthResponse(BaseModel):
    status: str
    service: str


# ---------------------------------------------------------
# Application
# ---------------------------------------------------------

app = FastAPI(
    title="Enterprise RAG API",
    description="RAG API using LangChain, Qdrant and Ollama.",
    version="1.1.0",
)

# Must come after app = FastAPI(...)
app.include_router(auth_router)
app.include_router(audit_router)
app.include_router(user_router)
app.state.limiter = limiter
app.add_exception_handler(
    RateLimitExceeded,
    _rate_limit_exceeded_handler,
)

# Security headers on every response.
app.add_middleware(SecurityHeadersMiddleware)

#Exception handler
register_exception_handlers(app)
# CORS: explicit origins only (comma-separated in .env). Never "*"
# while credentials are allowed.
CORS_ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ALLOWED_ORIGINS",
        "http://localhost:8501",
    ).split(",")
    if origin.strip()
]

if "*" in CORS_ALLOWED_ORIGINS:
    raise RuntimeError(
        "CORS_ALLOWED_ORIGINS must not contain '*' when "
        "credentials are allowed."
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "Idempotency-Key",
    ],
)

@app.get("/health", response_model=HealthResponse)
def health():
    return {
        "status": "healthy",
        "service": "enterprise-rag-api",
    }


@app.get("/ready")
async def readiness_check():
    """Readiness: can this process serve queries right now?

    /health is liveness (the process is up). /ready probes PostgreSQL,
    Qdrant and Ollama for real (results cached for
    READINESS_CACHE_SECONDS); a dependency never checked counts as
    unavailable. The registry is per process: in a multi-worker
    deployment each worker reports its own view.
    """

    await asyncio.to_thread(refresh_if_stale, get_qdrant_client())

    snapshot = dependency_registry.snapshot()
    unavailable = [
        name
        for name in READINESS_DEPENDENCIES
        if not snapshot[name]["available"]
    ]

    if unavailable:
        # Names only: no error text, hosts or ports.
        raise HTTPException(
            status_code=503,
            detail={
                "status": "not_ready",
                "unavailable_dependencies": unavailable,
            },
        )

    return {
        "status": "ready",
        "dependencies": snapshot,
    }


# Kubernetes / Compose style names. Liveness never checks dependencies:
# a database outage must not make the orchestrator restart the API in a
# loop. Readiness checks PostgreSQL, Qdrant and Ollama (bounded, cached).
app.add_api_route("/health/live", health, methods=["GET"], response_model=HealthResponse)
app.add_api_route("/health/ready", readiness_check, methods=["GET"])


# ---------------------------------------------------------
# Query endpoint
# ---------------------------------------------------------

@app.post("/query", response_model=QueryResponse)
async def query_rag(
    request: QueryRequest,
    http_request: Request,
    current_user=Depends(require_rag_access),
):

    # Audit metadata only: the question text is never recorded.
    audit = dict(
        event_type="rag.query",
        tenant_id=current_user["tenant_id"],
        user_id=current_user["id"],
        ip_address=client_ip(http_request),
    )

    def run_pipeline():
        # Blocking work (model loading, Qdrant, Ollama) runs in a worker
        # thread so the deadline below can interrupt the wait for it.
        return get_rag_service().ask(
            question=request.question,
            k=request.top_k,
            # From the authenticated user, never the request body.
            tenant_id=current_user["tenant_id"],
            history=[turn.model_dump() for turn in request.conversation_history],
        )

    try:
        async with request_deadline(settings.QUERY_DEADLINE_SECONDS):
            result = await asyncio.to_thread(run_pipeline)

        await asyncio.to_thread(
            record_audit_event,
            **audit,
            outcome="success",
            details={
                "query_length_chars": len(request.question),
                "top_k": request.top_k,
                "final_context_count": result.get(
                    "final_context_count", 0
                ),
                # Counts only, never the redacted values.
                "pii_redactions_context": (
                    result.get("pii_redactions") or {}
                ).get("context", 0),
                "pii_redactions_answer": (
                    result.get("pii_redactions") or {}
                ).get("answer", 0),
            },
        )

        return QueryResponse(
            answer=result.get("answer", ""),
            sources=result.get("sources", []),
            # Raw chunk text is for admins (debugging retrieval); other
            # roles get the answer and source metadata only.
            retrieved_contexts=(
                result.get("retrieved_contexts", [])
                if current_user["role"] == "admin"
                else []
            ),
            retrieval_method=result.get(
                "retrieval_method", "unknown"
            ),
            fallback_used=result.get("fallback_used", False),
            query_rewritten=result.get("query_rewritten", False),
            routing_strategy=result.get("routing_strategy"),
            abstained=result.get("abstained", False),
            pii_redacted=result.get("pii_redacted", False),
            candidates_retrieved=result.get(
                "candidates_retrieved", 0
            ),
            final_context_count=result.get(
                "final_context_count", 0
            ),
        )

    except TimeoutError:
        # The worker thread keeps running until its own client timeout
        # (Ollama/Qdrant/PostgreSQL); the caller is answered now.
        logger.warning("RAG query exceeded its deadline")
        await asyncio.to_thread(
            record_audit_event,
            **audit,
            outcome="failure",
            details={"top_k": request.top_k, "reason": "timeout"},
        )
        raise  # -> 504 REQUEST_TIMEOUT via the exception handler

    except DependencyUnavailable:
        # Only real outages (e.g. Ollama unreachable) get here; other
        # errors fall through to the generic 500 below.
        logger.warning("RAG query failed: dependency unavailable")
        await asyncio.to_thread(
            record_audit_event,
            **audit,
            outcome="failure",
            details={
                "top_k": request.top_k,
                "reason": "dependency_unavailable",
            },
        )
        raise  # -> 503 DEPENDENCY_UNAVAILABLE via the exception handler

    except Exception:
        logger.exception("RAG query failed")
        await asyncio.to_thread(
            record_audit_event,
            **audit,
            outcome="failure",
            details={"top_k": request.top_k},
        )
        raise HTTPException(
            status_code=500,
            detail="The RAG query could not be completed.",
        )


# ---------------------------------------------------------
# Document ingestion
# ---------------------------------------------------------

# @app.post("/ingest")
# async def upload_document(file: UploadFile = File(...)):

#     filename = Path(file.filename or "").name
#     extension = Path(filename).suffix.lower()

#     if not filename or extension not in ALLOWED_EXTENSIONS:
#         raise HTTPException(
#             status_code=400,
#             detail="Supported formats: PDF, DOCX, TXT and CSV.",
#         )

#     try:
#         content = await file.read(MAX_FILE_SIZE + 1)

#         if not content:
#             raise HTTPException(
#                 status_code=400,
#                 detail="Uploaded file is empty.",
#             )

#         if len(content) > MAX_FILE_SIZE:
#             raise HTTPException(
#                 status_code=413,
#                 detail="Maximum upload size is 10 MB.",
#             )

#         with tempfile.TemporaryDirectory() as temp_dir:
#             temp_path = Path(temp_dir) / filename
#             temp_path.write_bytes(content)

#             result = ingest_file(temp_path)

#         return {
#             "message": "Document ingested successfully.",
#             **result,
#         }

#     except HTTPException:
#         raise

#     except ValueError as exc:
#         raise HTTPException(
#             status_code=400,
#             detail=str(exc),
#         )

#     except Exception:
#         logger.exception("Document ingestion failed")
#         raise HTTPException(
#             status_code=500,
#             detail="Document ingestion failed.",
#         )

#     finally:
#         await file.close()


# Opaque client-chosen key (e.g. a UUID); limited to safe characters.
IDEMPOTENCY_KEY_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,255}$")


class IdempotencyConflict(Exception):
    """The Idempotency-Key was already used for a different file."""


def request_fingerprint(filename: str, content: bytes) -> str:
    return hashlib.sha256(filename.encode("utf-8") + b"\0" + content).hexdigest()


def _replay(job, fingerprint: str) -> dict:
    if job.request_fingerprint != fingerprint:
        raise IdempotencyConflict()
    return {
        "status": job.status,
        "document_id": str(job.document_id),
        "version": job.document_version,
        "job_id": str(job.id),
        "replayed": True,
    }


def register_pending_document(
    content: bytes,
    filename: str,
    tenant_id,
    owner_user_id,
    idempotency_key: str | None = None,
) -> dict:
    """Adapter onto the existing document lifecycle.

    Saves the file to durable storage, records a pending document
    version and queues its ingestion job, all in ONE transaction: the
    version and its job exist together or not at all, and the file is
    on disk before the commit. Embeddings and Qdrant indexing are left
    to the worker.

    With an idempotency key, a repeated request returns the job the
    key first created ("replayed": True) and creates nothing. Two
    concurrent requests with one key: the unique index lets only one
    commit; the other rolls back (removing its file) and replays.
    """

    fingerprint = (
        request_fingerprint(filename, content) if idempotency_key else None
    )

    if idempotency_key:
        with SessionLocal() as lookup:
            existing = find_job_by_idempotency_key(
                lookup, tenant_id, owner_user_id, idempotency_key
            )
            if existing is not None:
                return _replay(existing, fingerprint)

    db = SessionLocal()
    registered = None

    try:
        registered = DocumentIngestionService().register_upload(
            db,
            content,
            filename,
            tenant_id=tenant_id,
            owner_user_id=owner_user_id,
        )

        job = None
        if registered["status"] == "pending":
            job = create_job(
                db,
                tenant_id=tenant_id,
                user_id=owner_user_id,
                document_id=registered["document_id"],
                document_version=registered["version"],
                commit=False,
                idempotency_key=idempotency_key,
                request_fingerprint=fingerprint,
            )

        db.commit()

        return {
            "status": registered["status"],
            "document_id": registered["document_id"],
            "version": registered["version"],
            "job_id": str(job.id) if job else None,
            "replayed": False,
        }

    except IntegrityError:
        db.rollback()
        if registered and registered["saved_path"]:
            delete_version_file(registered["saved_path"])
        if not idempotency_key:
            raise
        # Lost the race to a concurrent request with the same key.
        with SessionLocal() as lookup:
            existing = find_job_by_idempotency_key(
                lookup, tenant_id, owner_user_id, idempotency_key
            )
        if existing is None:
            raise
        return _replay(existing, fingerprint)

    except Exception:
        db.rollback()
        if registered and registered["saved_path"]:
            delete_version_file(registered["saved_path"])
        raise

    finally:
        db.close()


@app.post(
    "/ingest",
    status_code=status.HTTP_202_ACCEPTED,
)
async def submit_ingestion(
    request: Request,
    file: UploadFile = File(...),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    current_user=Depends(require_editor),
):
    """Validate, store and queue a document; the worker indexes it.

    202 with a job ID when queued; 200 when identical content is
    already indexed (no job is created). With an Idempotency-Key
    header, retrying the same request returns the original job (202,
    header Idempotent-Replayed: true); reusing the key for a different
    file is a 422.
    """

    if idempotency_key is not None and not IDEMPOTENCY_KEY_PATTERN.fullmatch(
        idempotency_key
    ):
        raise HTTPException(
            status_code=400,
            detail="Idempotency-Key must be 1-255 characters: letters, digits, '.', '_', ':' or '-'.",
        )

    # Strip any client-supplied directory parts from the filename.
    filename = Path(file.filename or "").name
    size_bytes = None

    def audit_upload(outcome: str, reason: str | None = None, document_id=None, extra=None):
        # Metadata only: never the file contents.
        details = {"filename": filename, "size_bytes": size_bytes}
        if reason:
            details["reason"] = reason
        details.update(extra or {})
        record_audit_event(
            event_type="document.upload",
            outcome=outcome,
            tenant_id=current_user["tenant_id"],
            user_id=current_user["id"],
            resource_type="document",
            resource_id=document_id,
            ip_address=client_ip(request),
            details=details,
        )

    if not filename:
        await asyncio.to_thread(audit_upload, "failure", "missing_filename")
        raise HTTPException(
            status_code=400,
            detail="A filename is required.",
        )

    try:
        # Read at most one byte past the limit so oversized uploads
        # are detected without loading the whole file into memory.
        content = await file.read(UPLOAD_MAX_FILE_SIZE + 1)
        size_bytes = len(content)

        # Validate before anything is saved or processed.
        try:
            validate_upload(filename, content)
        except FileTooLargeError as exc:
            await asyncio.to_thread(audit_upload, "failure", "too_large")
            raise HTTPException(status_code=413, detail=str(exc))
        except ValueError as exc:
            await asyncio.to_thread(audit_upload, "failure", f"validation: {exc}")
            raise HTTPException(status_code=400, detail=str(exc))

        # Tenant and owner come from the token, never the request.
        result = await asyncio.to_thread(
            register_pending_document,
            content,
            filename,
            current_user["tenant_id"],
            current_user["id"],
            idempotency_key,
        )

        await asyncio.to_thread(
            audit_upload,
            "success",
            document_id=result["document_id"],
            extra={
                "status": "queued" if result["job_id"] else result["status"],
                "version": result["version"],
                "job_id": result["job_id"],
                "idempotent_replay": result["replayed"],
            },
        )

        if result["replayed"]:
            return JSONResponse(
                status_code=202,
                headers={"Idempotent-Replayed": "true"},
                content={
                    "job_id": result["job_id"],
                    "document_id": result["document_id"],
                    "version": result["version"],
                    # The job's current state, which may have moved on.
                    "status": result["status"],
                    "message": "Existing job returned for this Idempotency-Key",
                },
            )

        if result["job_id"] is None:
            return JSONResponse(
                status_code=200,
                content={
                    "job_id": None,
                    "document_id": result["document_id"],
                    "version": result["version"],
                    "status": "already_indexed",
                    "message": "This exact content is already indexed",
                },
            )

        return JSONResponse(
            status_code=202,
            content={
                "job_id": result["job_id"],
                "document_id": result["document_id"],
                "version": result["version"],
                "status": "queued",
                "message": "Document submitted for processing",
            },
        )

    except HTTPException:
        raise

    except IdempotencyConflict:
        await asyncio.to_thread(audit_upload, "failure", "idempotency_key_reused")
        raise HTTPException(
            status_code=422,
            detail="This Idempotency-Key was already used for a different file.",
        )

    except ValueError:
        await asyncio.to_thread(audit_upload, "failure", "processing_rejected")
        raise HTTPException(
            status_code=400,
            detail="The document could not be accepted.",
        )

    except Exception:
        logger.exception("Document submission failed")
        await asyncio.to_thread(audit_upload, "failure", "internal_error")
        raise HTTPException(
            status_code=500,
            detail="Document submission failed.",
        )

    finally:
        await file.close()


@app.get("/ingestion-jobs/{job_id}")
def get_ingestion_job(
    job_id: str,
    current_user=Depends(require_viewer),
):
    db = SessionLocal()

    try:
        # Malformed, unknown and other-tenant IDs all return 404.
        job = get_job(
            db=db,
            job_id=job_id,
            tenant_id=current_user["tenant_id"],
        )

        if job is None:
            raise HTTPException(
                status_code=404,
                detail="Job not found",
            )

        return {
            "job_id": str(job.id),
            "document_id": str(job.document_id),
            "document_version": job.document_version,
            "status": job.status,
            "attempts": job.attempts,
            # User-safe text only; details stay in the worker log.
            "error_message": job.error_message,
            "created_at": job.created_at.isoformat(),
            "started_at": (
                job.started_at.isoformat() if job.started_at else None
            ),
            "completed_at": (
                job.completed_at.isoformat()
                if job.completed_at else None
            ),
        }

    finally:
        db.close()

# ---------------------------------------------------------
# List documents
# ---------------------------------------------------------

@app.get("/documents")
def list_documents(
    current_user=Depends(require_viewer),
):

    tenant_id = current_user["tenant_id"]

    db = SessionLocal()

    try:
        # PostgreSQL is the source of truth for which documents
        # a tenant owns; only this tenant's rows are returned.
        rows = db.scalars(
            select(Document)
            .where(Document.tenant_id == uuid.UUID(tenant_id))
            .order_by(Document.created_at.desc())
        ).all()

        documents = [
            {
                "document_id": str(document.id),
                "source": document.filename,
                "file_type": document.file_type,
                "document_hash": document.document_hash,
                "ingested_at": document.updated_at.isoformat(),
                "chunk_count": document.chunk_count,
                "version": document.current_version,
                "status": document.status,
            }
            for document in rows
        ]

        return {
            "collection": COLLECTION_NAME,
            "total_documents": len(documents),
            "documents": documents,
        }

    except Exception:
        logger.exception("Document listing failed")
        raise HTTPException(
            status_code=500,
            detail="Could not list documents.",
        )

    finally:
        db.close()


# ---------------------------------------------------------
# Get document details
# ---------------------------------------------------------

@app.get("/documents/{document_id}")
def get_document(
    document_id: str,
    request: Request,
    current_user=Depends(require_viewer),
):

    tenant_id = current_user["tenant_id"]

    db = SessionLocal()

    try:
        # 404 unless the document belongs to the caller's tenant.
        document = get_tenant_document(
            db,
            document_id,
            tenant_id,
            user_id=current_user["id"],
            ip_address=client_ip(request),
        )

        client = get_qdrant_client()

        # Chunk lookup is tenant-scoped too (defence in depth).
        points, _ = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=document_filter(document.id, tenant_id),
            limit=1000,
            with_payload=True,
            with_vectors=False,
        )

        return {
            "document_id": str(document.id),
            "source": document.filename,
            "file_type": document.file_type,
            "document_hash": document.document_hash,
            "ingested_at": document.updated_at.isoformat(),
            "version": document.current_version,
            "status": document.status,
            "chunk_count": len(points),
            "chunks": [
                {
                    "chunk_index": (
                        point.payload or {}
                    ).get("metadata", {}).get("chunk_index"),
                    "start_index": (
                        point.payload or {}
                    ).get("metadata", {}).get("start_index"),
                }
                for point in points
            ],
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception("Document lookup failed")
        raise HTTPException(
            status_code=500,
            detail="Could not retrieve document details.",
        )

    finally:
        db.close()


# ---------------------------------------------------------
# Delete document
# ---------------------------------------------------------

@app.delete("/documents/{document_id}")
def delete_document(
    document_id: str,
    request: Request,
    current_user=Depends(require_editor),
):

    tenant_id = current_user["tenant_id"]
    ip_address = client_ip(request)

    db = SessionLocal()

    try:
        # 404 unless the document belongs to the caller's tenant.
        document = get_tenant_document(
            db,
            document_id,
            tenant_id,
            user_id=current_user["id"],
            ip_address=ip_address,
        )
        filename = document.filename

        client = get_qdrant_client()

        # The same tenant filter applies to the Qdrant delete, so
        # it can never remove another tenant's points.
        qdrant_filter = document_filter(document.id, tenant_id)

        result = client.count(
            collection_name=COLLECTION_NAME,
            count_filter=qdrant_filter,
            exact=True,
        )

        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=FilterSelector(filter=qdrant_filter),
            wait=True,
        )

        # Remove the PostgreSQL record (versions cascade) so the
        # document disappears from listings and a re-upload starts
        # fresh instead of returning "already_indexed".
        db.delete(document)  # versions and ingestion jobs cascade
        db.commit()

        # Stored uploads go too; best effort, after the commit, so a
        # failure here never leaves a half-deleted record.
        try:
            delete_document_files(tenant_id, document.id)
        except Exception:
            logger.exception("Could not delete stored files for %s", document.id)

        record_audit_event(
            event_type="document.delete",
            outcome="success",
            tenant_id=tenant_id,
            user_id=current_user["id"],
            resource_type="document",
            resource_id=str(document.id),
            ip_address=ip_address,
            details={
                "filename": filename,
                "deleted_chunks": result.count,
            },
        )

        return {
            "message": "Document deleted successfully.",
            "document_id": str(document.id),
            "deleted_chunks": result.count,
            "collection": COLLECTION_NAME,
        }

    except HTTPException:
        raise

    except Exception:
        db.rollback()
        logger.exception("Document deletion failed")
        record_audit_event(
            event_type="document.delete",
            outcome="failure",
            tenant_id=tenant_id,
            user_id=current_user["id"],
            resource_type="document",
            resource_id=str(document_id)[:255],
            ip_address=ip_address,
            details={"reason": "internal_error"},
        )
        raise HTTPException(
            status_code=500,
            detail="Could not delete document.",
        )

    finally:
        db.close()
        
        
        
# logger = logging.getLogger("rag.api")


# @app.middleware("http")
# async def request_observability(request: Request, call_next):

#     request_id = str(uuid.uuid4())
#     start = time.perf_counter()

#     try:
#         response = await call_next(request)

#         response.headers["X-Request-ID"] = request_id

#         logger.info(
#             "api_request_completed",
#             extra={
#                 "request_id": request_id,
#                 "duration_ms": round(
#                     (time.perf_counter() - start) * 1000,
#                     2,
#                 ),
#             },
#         )

#         return response

#     except Exception:
#         logger.exception(
#             "api_request_failed",
#             extra={"request_id": request_id},
#         )
#         raise




from app.observability.context import (
    set_request_id,
    reset_request_id,
)

logger = logging.getLogger("rag.api")


@app.middleware("http")
async def request_observability(request: Request, call_next):

    request_id = str(uuid.uuid4())
    token = set_request_id(request_id)
    start = time.perf_counter()

    try:
        response = await call_next(request)

        duration_ms = round(
            (time.perf_counter() - start) * 1000,
            2,
        )

        response.headers["X-Request-ID"] = request_id

        logger.info(
            "api_request_completed",
            extra={
                "request_id": request_id,
                "duration_ms": duration_ms,
                "operation": request.url.path,
            },
        )

        return response

    except Exception:
        logger.exception(
            "api_request_failed",
            extra={
                "request_id": request_id,
                "operation": request.url.path,
            },
        )
        raise

    finally:
        reset_request_id(token)




@app.post(
    "/feedback",
    response_model=FeedbackResponse,
)
def submit_feedback(payload: FeedbackRequest):

    if payload.rating < 1 or payload.rating > 5:
        raise HTTPException(
            status_code=422,
            detail="Rating must be between 1 and 5.",
        )

    db = SessionLocal()

    try:
        feedback = RAGFeedback(
            request_id=payload.request_id,
            question=payload.question,
            answer=payload.answer,
            rating=payload.rating,
            category=payload.category,
            comment=payload.comment,
        )

        db.add(feedback)
        db.commit()
        db.refresh(feedback)

        return FeedbackResponse(
            status="saved",
            feedback_id=feedback.id,
        )

    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Unable to save feedback.",
        )

    finally:
        db.close()





@app.get(
    "/feedback/analytics",
    response_model=FeedbackAnalyticsResponse,
)
def feedback_analytics():

    return get_feedback_analytics()

# ---------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------

import hmac
import ipaddress

from fastapi import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.observability.middleware import MetricsMiddleware
from app.observability.queue_metrics import (
    update_dependency_gauges,
    update_queue_depth,
)

# Added last, so it is the outermost middleware: it times the whole
# request, including CORS, security headers and request logging.
app.add_middleware(MetricsMiddleware)


def _metrics_access_allowed(request: Request) -> bool:
    """Operational metrics are for the monitoring system only.

    With METRICS_BEARER_TOKEN set, the scraper must send it as a bearer
    token. Without one, only loopback clients are allowed. The socket
    peer address is used, never X-Forwarded-For (client-controlled).
    """

    token = settings.METRICS_BEARER_TOKEN
    if token:
        supplied = request.headers.get("authorization", "")
        return hmac.compare_digest(
            supplied.encode(), f"Bearer {token}".encode()
        )

    host = request.client.host if request.client else ""
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _refresh_scrape_gauges() -> None:
    # Queue depth is a PostgreSQL count (fleet-wide); dependency gauges
    # come from the registry, re-probed when stale.
    try:
        refresh_if_stale(get_qdrant_client())
    finally:
        update_dependency_gauges()

    with SessionLocal() as db:
        update_queue_depth(db)


@app.get("/metrics", include_in_schema=False)
async def metrics(request: Request):
    if not _metrics_access_allowed(request):
        raise HTTPException(status_code=403, detail="Forbidden")

    try:
        await asyncio.to_thread(_refresh_scrape_gauges)
    except Exception:
        # PostgreSQL down: still serve every other metric; the queue
        # gauge keeps its last value and rag_dependency_up shows why.
        logger.warning("Could not refresh queue-depth metrics", exc_info=True)

    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )
