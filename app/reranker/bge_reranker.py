"""Cross-encoder reranker using BAAI/bge-reranker-base (Hugging Face).

Requires the optional `reranker` dependency group (`sentence-transformers`) —
see pyproject.toml. The model is loaded lazily on first use rather than at
import time, so simply importing this module (or leaving ENABLE_RERANKER=false)
costs nothing; the ~1.1GB model only loads into memory once a query actually
needs reranking.
"""

import logging

from app.reranker.base import BaseReranker
from app.retrieval.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)

_MODEL_NAME = "BAAI/bge-reranker-base"


class BGEReranker(BaseReranker):
    """Reranks candidates with a local cross-encoder, scoring each (query, chunk) pair."""

    def __init__(self) -> None:
        self._model = None  # lazily set to a sentence_transformers.CrossEncoder

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise ImportError(
                    "BGEReranker requires the 'reranker' extra. Install it with: "
                    "uv sync --extra reranker"
                ) from exc

            logger.info("Loading cross-encoder reranker '%s' (first use only)...", _MODEL_NAME)
            self._model = CrossEncoder(_MODEL_NAME)
            logger.info("Reranker model loaded")
        return self._model

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_n: int
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []

        model = self._get_model()
        pairs = [(query, chunk.text) for chunk in candidates]
        scores = model.predict(pairs)

        ranked = sorted(
            zip(candidates, scores, strict=True), key=lambda pair: pair[1], reverse=True
        )
        return [chunk for chunk, _ in ranked[:top_n]]
