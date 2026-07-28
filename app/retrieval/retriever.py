"""Retrieval orchestration: embed the query, fetch candidates from the vector
store, and (when enabled) let a reranker narrow them down to the final
context set.

Reranking is controlled by `settings.enable_reranker`. When off, we search
FAISS directly for `top_k` results. When on, the module-level `retriever`
singleton below uses `BGEReranker` (a local BAAI/bge-reranker-base
cross-encoder — see app/reranker/bge_reranker.py); pass a different
`BaseReranker` implementation into `Retriever(...)` to use something else.
"""

import asyncio
import logging

from app.config.settings import settings
from app.reranker.base import BaseReranker
from app.reranker.identity_reranker import IdentityReranker
from app.retrieval import embedding_service
from app.retrieval.vector_store import RetrievedChunk, vector_store

logger = logging.getLogger(__name__)


class Retriever:
    def __init__(self, reranker: BaseReranker | None = None) -> None:
        self._reranker = reranker or IdentityReranker()

    async def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Return the `top_k` chunks most relevant to `query`."""
        final_k = top_k or settings.top_k
        query_embedding = await embedding_service.embed_query(query)

        if not settings.enable_reranker:
            return await vector_store.search(query_embedding, top_k=final_k)

        # Fetch a wider candidate pool than we need so the reranker has
        # something meaningful to reorder instead of just truncating.
        candidate_k = final_k * settings.rerank_candidate_multiplier
        candidates = await vector_store.search(query_embedding, top_k=candidate_k)

        # Cross-encoder inference is CPU-bound and synchronous; run it off the
        # event loop so it doesn't block other concurrent requests.
        return await asyncio.to_thread(self._reranker.rerank, query, candidates, final_k)


def _build_default_reranker() -> BaseReranker:
    if not settings.enable_reranker:
        return IdentityReranker()

    # Imported lazily so sentence-transformers/torch are only loaded into
    # memory when reranking is actually turned on.
    from app.reranker.bge_reranker import BGEReranker

    return BGEReranker()


# Module-level singleton, its reranker chosen based on settings.enable_reranker.
retriever = Retriever(reranker=_build_default_reranker())
