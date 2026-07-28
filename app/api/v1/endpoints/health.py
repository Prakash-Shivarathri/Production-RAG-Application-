"""Liveness/readiness endpoint."""

from fastapi import APIRouter

from app.retrieval.vector_store import vector_store

router = APIRouter()


@router.get("/health", summary="Health check")
async def health_check() -> dict:
    return {"status": "ok", "vectors_indexed": vector_store.size}
