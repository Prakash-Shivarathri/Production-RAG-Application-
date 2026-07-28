"""FAISS-backed vector store with an in-memory docstore for chunk metadata.

FAISS only stores vectors and returns integer positions on search, so we
keep a parallel `docstore` list mapping each FAISS row to the chunk text and
its source metadata. Both are persisted together to disk so the index
survives process restarts.

Thread-safety: a single `asyncio.Lock` serializes writes (index mutation is
not thread-safe in FAISS); reads are safe to run concurrently with each other.
"""

import asyncio
import logging
import pickle
from dataclasses import dataclass, field
from typing import Any

import faiss
import numpy as np

from app.config.settings import settings
from app.utils.exceptions import EmptyIndexError

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """A single search result: the stored text plus its similarity score."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0


class FAISSVectorStore:
    """A cosine-similarity FAISS index paired with a metadata docstore."""

    def __init__(self, dimension: int) -> None:
        self._dimension = dimension
        # IndexFlatIP performs exact inner-product search; combined with
        # L2-normalized vectors below, inner product is equivalent to cosine
        # similarity. Flat search is O(n) but is accurate and plenty fast
        # for small/medium collections, which is our target scale.
        self._index = faiss.IndexFlatIP(dimension)
        self._docstore: list[dict[str, Any]] = []
        self._lock = asyncio.Lock()

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0  # avoid division by zero for degenerate vectors
        return vectors / norms

    async def add(
        self, texts: list[str], embeddings: list[list[float]], metadata: list[dict[str, Any]]
    ) -> int:
        """Add chunks and their embeddings to the index. Returns the number added."""
        if not (len(texts) == len(embeddings) == len(metadata)):
            raise ValueError("texts, embeddings, and metadata must be the same length")

        vectors = self._normalize(np.array(embeddings, dtype=np.float32))

        async with self._lock:
            self._index.add(vectors)
            self._docstore.extend(
                {"text": text, "metadata": meta}
                for text, meta in zip(texts, metadata, strict=True)
            )

        logger.info(
            "Added %d chunks to the vector store (total=%d)", len(texts), self._index.ntotal
        )
        return len(texts)

    async def search(
        self, query_embedding: list[float], top_k: int | None = None
    ) -> list[RetrievedChunk]:
        """Return the `top_k` chunks most similar to `query_embedding`."""
        if self._index.ntotal == 0:
            raise EmptyIndexError("The vector store is empty. Ingest documents before querying.")

        top_k = min(top_k or settings.top_k, self._index.ntotal)
        query_vector = self._normalize(np.array([query_embedding], dtype=np.float32))

        scores, indices = self._index.search(query_vector, top_k)

        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0], strict=True):
            if idx == -1:
                continue
            entry = self._docstore[idx]
            results.append(
                RetrievedChunk(text=entry["text"], metadata=entry["metadata"], score=float(score))
            )
        return results

    @property
    def size(self) -> int:
        return self._index.ntotal

    async def save(self) -> None:
        """Persist the FAISS index and docstore to disk."""
        settings.faiss_index_dir.mkdir(parents=True, exist_ok=True)
        async with self._lock:
            faiss.write_index(self._index, str(settings.faiss_index_path))
            with open(settings.docstore_path, "wb") as f:
                pickle.dump(self._docstore, f)
        logger.info(
            "Saved vector store (%d vectors) to %s", self._index.ntotal, settings.faiss_index_dir
        )

    @classmethod
    def load_or_create(cls, dimension: int) -> "FAISSVectorStore":
        """Load a persisted index from disk, or create a fresh one if none exists."""
        store = cls(dimension)
        if settings.faiss_index_path.exists() and settings.docstore_path.exists():
            store._index = faiss.read_index(str(settings.faiss_index_path))
            with open(settings.docstore_path, "rb") as f:
                store._docstore = pickle.load(f)
            logger.info("Loaded existing vector store with %d vectors", store._index.ntotal)
        else:
            logger.info("No existing vector store found; starting with an empty index")
        return store


# Module-level singleton, initialized at application startup (see app.main).
vector_store = FAISSVectorStore.load_or_create(settings.embedding_dimension)
