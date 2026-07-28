"""FastAPI application entrypoint.

Run locally with: uv run uvicorn app.main:app --reload
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.v1.router import api_router
from app.config.logging import configure_logging
from app.config.settings import settings
from app.utils.exceptions import register_exception_handlers

configure_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logger.info("Starting up in '%s' environment", settings.environment)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.faiss_index_dir.mkdir(parents=True, exist_ok=True)
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="Production RAG Application",
    description="A Retrieval-Augmented Generation API powered by FastAPI, FAISS, and Gemini.",
    version="0.1.0",
    lifespan=lifespan,
)

register_exception_handlers(app)
app.include_router(api_router)


@app.get("/", include_in_schema=False)
async def root() -> dict:
    return {"message": "Production RAG Application is running. See /docs for the API reference."}
