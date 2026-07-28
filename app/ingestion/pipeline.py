"""Ingestion pipeline: parses an uploaded document into structured sections,
chunks each section, tags every chunk with a breadcrumb (document + section +
page, whichever are available), embeds the chunks, and writes them into the
vector store.

The breadcrumb is what keeps a chunk meaningful in isolation — a chunk that
only says "employees are eligible after 90 days" is useless once separated
from the fact that it's under "Health Insurance" on page 12. Prepending that
context before embedding means the embedding itself carries it, not just the
displayed text.
"""

import logging

from app.ingestion.document_loader import DocumentSection, load_document
from app.ingestion.text_splitter import split_text
from app.retrieval import embedding_service
from app.retrieval.vector_store import vector_store

logger = logging.getLogger(__name__)


def _build_breadcrumb(filename: str, section: DocumentSection) -> str:
    parts = [f"Document: {filename}"]
    if section.heading:
        parts.append(f"Section: {section.heading}")
    if section.page is not None:
        parts.append(f"Page: {section.page}")
    return " | ".join(parts)


async def ingest_document(filename: str, file_bytes: bytes) -> int:
    """Parse, chunk, embed, and index one uploaded document.

    Returns the number of chunks added to the vector store.
    """
    sections = load_document(filename, file_bytes)

    chunks: list[str] = []
    metadata: list[dict] = []
    for section in sections:
        breadcrumb = _build_breadcrumb(filename, section)
        for piece in split_text(section.text):
            chunks.append(f"{breadcrumb}\n\n{piece}")
            metadata.append(
                {
                    "source": filename,
                    "chunk_index": len(chunks) - 1,
                    "heading": section.heading,
                    "page": section.page,
                }
            )

    embeddings = await embedding_service.embed_documents(chunks)
    added = await vector_store.add(chunks, embeddings, metadata)
    await vector_store.save()

    logger.info("Ingested '%s' into %d chunks", filename, added)
    return added
