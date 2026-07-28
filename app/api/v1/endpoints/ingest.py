"""Document ingestion endpoint."""

import logging

from fastapi import APIRouter, UploadFile

from app.api.schemas.ingest import IngestResponse
from app.ingestion.pipeline import ingest_document
from app.retrieval.vector_store import vector_store

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/ingest", response_model=IngestResponse, summary="Upload and index a document")
async def ingest(file: UploadFile) -> IngestResponse:
    file_bytes = await file.read()
    chunks_added = await ingest_document(file.filename, file_bytes)
    return IngestResponse(
        filename=file.filename,
        chunks_added=chunks_added,
        total_vectors=vector_store.size,
    )
