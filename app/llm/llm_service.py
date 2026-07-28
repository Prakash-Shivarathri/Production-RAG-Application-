"""Wraps the Gemini generation API for answering questions from context.

Exposes a single streaming generator so the API layer can forward tokens to
the client as they arrive (Server-Sent Events) instead of waiting for the
full answer.
"""

import logging
from collections.abc import AsyncIterator

from google import genai
from google.genai import types

from app.config.settings import settings
from app.prompts.templates import RAG_SYSTEM_INSTRUCTION, build_rag_prompt
from app.utils.exceptions import GeminiAPIError

logger = logging.getLogger(__name__)

_client = genai.Client(api_key=settings.gemini_api_key)


async def generate_answer_stream(
    question: str, context_chunks: list[str]
) -> AsyncIterator[str]:
    """Stream an answer to `question`, grounded in `context_chunks`, token by token."""
    prompt = build_rag_prompt(question, context_chunks)

    try:
        stream = await _client.aio.models.generate_content_stream(
            model=settings.llm_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=RAG_SYSTEM_INSTRUCTION,
                temperature=0.2,
            ),
        )
        async for chunk in stream:
            if chunk.text:
                yield chunk.text
    except Exception as exc:
        raise GeminiAPIError(f"Generation request failed: {exc}") from exc
