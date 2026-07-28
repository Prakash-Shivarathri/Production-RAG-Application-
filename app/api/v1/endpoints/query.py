"""Query endpoint: streams a grounded answer back over Server-Sent Events.

Event sequence sent to the client:
  1. one `sources` event carrying the retrieved chunks used as context
  2. a stream of `token` events, one per generated text fragment
  3. a final `done` event marking the end of the response
"""

import json
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.api.schemas.query import QueryRequest
from app.llm.llm_service import generate_answer_stream
from app.retrieval.retriever import retriever
from app.utils.exceptions import RAGError

logger = logging.getLogger(__name__)
router = APIRouter()


def _sse(event: str, data: dict | str) -> str:
    payload = data if isinstance(data, str) else json.dumps(data)
    return f"event: {event}\ndata: {payload}\n\n"


async def _stream_answer(request: QueryRequest) -> AsyncIterator[str]:
    # The HTTP status is already committed once streaming starts, so failures
    # here can't become a normal error response — they're surfaced as an
    # `error` SSE event instead, and the RAGError handler in app.utils.exceptions
    # only covers failures raised before this generator begins.
    try:
        context = await retriever.retrieve(request.question)

        sources = [
            {
                "text": chunk.text,
                "source": chunk.metadata.get("source", "unknown"),
                "heading": chunk.metadata.get("heading"),
                "page": chunk.metadata.get("page"),
                "score": chunk.score,
            }
            for chunk in context
        ]
        yield _sse("sources", {"sources": sources})

        context_texts = [chunk.text for chunk in context]
        async for token in generate_answer_stream(request.question, context_texts):
            yield _sse("token", {"text": token})

        yield _sse("done", {})
    except RAGError as exc:
        logger.warning("Query failed: %s", exc.message)
        yield _sse("error", {"error": exc.__class__.__name__, "detail": exc.message})


@router.post("/query", summary="Ask a question, streamed via Server-Sent Events")
async def query(request: QueryRequest) -> StreamingResponse:
    return StreamingResponse(_stream_answer(request), media_type="text/event-stream")
