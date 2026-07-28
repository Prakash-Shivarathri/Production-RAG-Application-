"""Default reranker: a no-op pass-through.

Keeps the candidates in their existing vector-similarity order and simply
truncates to `top_n`. This is the safe default when no dedicated reranking
model/API is configured. Swap in a real reranker (e.g. a cross-encoder or a
hosted reranking API) by implementing `BaseReranker` and wiring it into
`app.retrieval.retriever.Retriever`.
"""

from app.reranker.base import BaseReranker
from app.retrieval.vector_store import RetrievedChunk


class IdentityReranker(BaseReranker):
    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_n: int
    ) -> list[RetrievedChunk]:
        return candidates[:top_n]
