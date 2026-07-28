"""Request/response models for the evaluation endpoints."""

from pydantic import BaseModel


class EvalRunResponse(BaseModel):
    run_id: str
    status: str
    total_cases: int


class EvalRunStatusResponse(BaseModel):
    run_id: str
    status: str
    total_cases: int
    completed_cases: int
    error: str | None = None
