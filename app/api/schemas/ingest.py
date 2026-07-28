"""Request/response models for the ingestion endpoint."""

from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    filename: str
    chunks_added: int = Field(..., description="Number of text chunks added to the vector store")
    total_vectors: int = Field(..., description="Total vectors in the store after this ingestion")
