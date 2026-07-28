"""Aggregates all v1 endpoint routers into a single APIRouter."""

from fastapi import APIRouter

from app.api.v1.endpoints import evaluate, health, ingest, query

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health.router, tags=["health"])
api_router.include_router(ingest.router, tags=["ingestion"])
api_router.include_router(query.router, tags=["query"])
api_router.include_router(evaluate.router, tags=["evaluation"])
