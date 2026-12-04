import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.exceptions import RAGException

logger = logging.getLogger(__name__)


def register_exception_handlers(app: FastAPI):

    @app.exception_handler(RAGException)
    async def rag_exception_handler(
        request: Request,
        exc: RAGException,
    ):
        logger.error(
            "RAG application error",
            extra={
                "error_code": exc.code,
                "path": request.url.path,
            },
        )

        status_code = 503 if exc.code == "DEPENDENCY_UNAVAILABLE" else 500

        return JSONResponse(
            status_code=status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                }
            },
        )

    @app.exception_handler(TimeoutError)
    async def timeout_exception_handler(
        request: Request,
        exc: TimeoutError,
    ):
        logger.warning(
            "Request deadline exceeded",
            extra={"path": request.url.path},
        )

        # Generic message only: no internal details to the client.
        return JSONResponse(
            status_code=504,
            content={
                "error": {
                    "code": "REQUEST_TIMEOUT",
                    "message": "The request exceeded its time limit",
                }
            },
        )

    @app.exception_handler(Exception)
    async def unexpected_exception_handler(
        request: Request,
        exc: Exception,
    ):
        logger.exception(
            "Unexpected application error",
            extra={"path": request.url.path},
        )

        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "INTERNAL_SERVER_ERROR",
                    "message": "An unexpected error occurred",
                }
            },
        )