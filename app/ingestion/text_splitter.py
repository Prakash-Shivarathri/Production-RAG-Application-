"""Splits long text into overlapping chunks suitable for embedding.

Uses a recursive character splitter: it tries to break on paragraph
boundaries first, then sentences, then words, only falling back to a hard
character cut if nothing else fits within `chunk_size`. This keeps chunks
semantically coherent instead of severing sentences mid-word.
"""

import logging

from app.config.settings import settings

logger = logging.getLogger(__name__)

# Ordered from "most preferred" to "last resort" split points.
_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _split_on_separator(text: str, separator: str) -> list[str]:
    if separator == "":
        return list(text)
    return text.split(separator)


def _recursive_split(text: str, separators: list[str], chunk_size: int) -> list[str]:
    """Break `text` into pieces no larger than `chunk_size`, preferring earlier separators."""
    if len(text) <= chunk_size:
        return [text]

    separator, *remaining_separators = separators
    parts = _split_on_separator(text, separator)

    chunks: list[str] = []
    current = ""
    for part in parts:
        candidate = current + separator + part if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            # A single part may itself exceed chunk_size; split it further.
            if len(part) > chunk_size and remaining_separators:
                chunks.extend(_recursive_split(part, remaining_separators, chunk_size))
                current = ""
            else:
                current = part
    if current:
        chunks.append(current)

    return chunks


def split_text(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[str]:
    """Split `text` into overlapping chunks of at most `chunk_size` characters."""
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap

    raw_chunks = _recursive_split(text.strip(), _SEPARATORS, chunk_size)
    raw_chunks = [c.strip() for c in raw_chunks if c.strip()]

    if chunk_overlap <= 0 or len(raw_chunks) <= 1:
        return raw_chunks

    # Stitch a trailing slice of each chunk onto the front of the next one,
    # so retrieval doesn't lose context that fell right on a chunk boundary.
    overlapped: list[str] = [raw_chunks[0]]
    for chunk in raw_chunks[1:]:
        previous_tail = overlapped[-1][-chunk_overlap:]
        overlapped.append(f"{previous_tail} {chunk}".strip())

    logger.debug("Split text (%d chars) into %d chunks", len(text), len(overlapped))
    return overlapped
