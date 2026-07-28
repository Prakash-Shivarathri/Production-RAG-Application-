"""Reranker interface.

A reranker takes the candidate chunks returned by vector search (which are
ranked purely by embedding similarity) and reorders/truncates them using a
more precise, usually more expensive signal — e.g. a cross-encoder model or
a hosted reranking API. Keeping this behind an interface lets the retriever
stay agnostic to which reranking strategy is plugged in.
"""

from abc import ABC, abstractmethod

from app.retrieval.vector_store import RetrievedChunk


class BaseReranker(ABC):
    """Base class for all rerankers."""

    @abstractmethod
    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_n: int
    ) -> list[RetrievedChunk]:
        """Return at most `top_n` chunks from `candidates`, reordered by relevance to `query`."""
        raise NotImplementedError
