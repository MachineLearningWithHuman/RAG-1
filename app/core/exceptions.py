class RAGException(Exception):
    """Base exception for the RAG application."""

    def __init__(
        self,
        message: str,
        code: str = "RAG_ERROR",
    ):
        self.message = message
        self.code = code
        super().__init__(message)


class DependencyUnavailable(RAGException):
    def __init__(self, dependency: str):
        super().__init__(
            message=f"{dependency} is temporarily unavailable",
            code="DEPENDENCY_UNAVAILABLE",
        )


class RetrievalError(RAGException):
    def __init__(self, message="Document retrieval failed"):
        super().__init__(message, "RETRIEVAL_ERROR")


class GenerationError(RAGException):
    def __init__(self, message="Answer generation failed"):
        super().__init__(message, "GENERATION_ERROR")


class IngestionError(RAGException):
    def __init__(self, message="Document ingestion failed"):
        super().__init__(message, "INGESTION_ERROR")