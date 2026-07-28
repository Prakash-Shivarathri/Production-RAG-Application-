"""Wraps the Gemini embedding API.

Centralizes all embedding calls behind two functions (single query vs. batch
documents) so retry/error-handling logic lives in one place rather than
being duplicated at every call site.
"""

import logging

from google import genai
from google.genai import types
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.config.settings import settings
from app.utils.batching import chunked
from app.utils.exceptions import GeminiAPIError

logger = logging.getLogger(__name__)

_client = genai.Client(api_key=settings.gemini_api_key)

# Gemini embedding API caps how many texts can be embedded in one request.
_MAX_BATCH_SIZE = 100

_retry_on_transient_errors = retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type(Exception),
)


@_retry_on_transient_errors
async def _embed_batch(texts: list[str], task_type: str) -> list[list[float]]:
    try:
        response = await _client.aio.models.embed_content(
            model=settings.embedding_model,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=settings.embedding_dimension,
            ),
        )
    except Exception as exc:
        raise GeminiAPIError(f"Embedding request failed: {exc}") from exc

    return [embedding.values for embedding in response.embeddings]


async def embed_documents(texts: list[str]) -> list[list[float]]:
    """Embed a batch of document chunks for storage in the vector index."""
    embeddings: list[list[float]] = []
    for batch in chunked(texts, _MAX_BATCH_SIZE):
        embeddings.extend(await _embed_batch(batch, task_type="RETRIEVAL_DOCUMENT"))
    logger.info("Embedded %d document chunks", len(texts))
    return embeddings


async def embed_query(text: str) -> list[float]:
    """Embed a single user query for similarity search against the index."""
    embeddings = await _embed_batch([text], task_type="RETRIEVAL_QUERY")
    return embeddings[0]
