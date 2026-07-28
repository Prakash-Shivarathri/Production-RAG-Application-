"""Application-specific exceptions and their FastAPI handlers.

Services raise these instead of generic Exceptions so the API layer can map
failures to the correct HTTP status code without inspecting error strings.
"""

import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


class RAGError(Exception):
    """Base class for all application-raised errors."""

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


class DocumentParsingError(RAGError):
    """Raised when an uploaded document cannot be parsed into text."""

    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT


class UnsupportedFileTypeError(RAGError):
    """Raised when an uploaded file's extension has no registered loader."""

    status_code = status.HTTP_415_UNSUPPORTED_MEDIA_TYPE


class EmptyIndexError(RAGError):
    """Raised when a query is issued but the vector store has no documents."""

    status_code = status.HTTP_400_BAD_REQUEST


class GeminiAPIError(RAGError):
    """Raised when the Gemini embedding or generation API fails."""

    status_code = status.HTTP_502_BAD_GATEWAY


def register_exception_handlers(app: FastAPI) -> None:
    """Attach a handler that converts RAGError subclasses into JSON responses."""

    @app.exception_handler(RAGError)
    async def rag_error_handler(request: Request, exc: RAGError) -> JSONResponse:
        logger.warning("%s: %s", exc.__class__.__name__, exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.__class__.__name__, "detail": exc.message},
        )
