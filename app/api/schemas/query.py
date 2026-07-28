"""Request/response models for the query endpoint."""

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user's natural-language question")
    # top_k is fixed via settings.top_k (currently 4) for now, not overridable per request.


class SourceChunk(BaseModel):
    text: str
    source: str
    heading: str | None = None
    page: int | None = None
    score: float
