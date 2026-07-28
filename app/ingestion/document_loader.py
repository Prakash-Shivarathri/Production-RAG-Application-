"""Document loaders that turn uploaded files into structured sections.

Each loader returns a list of `DocumentSection`s rather than one flat string,
preserving whatever structural signal the source format offers (headings,
page numbers). That signal gets carried into every chunk downstream (see
app/ingestion/pipeline.py), which is what stops a chunk like "...eligible
after 90 days" from losing the "Health Insurance" heading that gave it
meaning — the same problem shows up whether the corpus is one huge manual or
many small documents that happen to share generic vocabulary.

New file types can be supported by adding a loader function and registering
it in `EXTENSION_LOADERS`, without touching any calling code.
"""

import io
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass

import pypdf
from docx import Document as DocxDocument

from app.utils.exceptions import DocumentParsingError, UnsupportedFileTypeError

logger = logging.getLogger(__name__)


@dataclass
class DocumentSection:
    """A logical piece of a document, with whatever structural context is available."""

    text: str
    heading: str | None = None
    page: int | None = None


def _load_pdf(file_bytes: bytes) -> list[DocumentSection]:
    # pypdf exposes text only, not font size/style, so real heading detection
    # would rely on unreliable text heuristics. Page number is the one
    # structural anchor we can extract with confidence, so we section by page.
    try:
        reader = pypdf.PdfReader(io.BytesIO(file_bytes))
        sections = []
        for i, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if text:
                sections.append(DocumentSection(text=text, page=i + 1))
        return sections
    except Exception as exc:  # pypdf raises various error types
        raise DocumentParsingError(f"Failed to parse PDF: {exc}") from exc


def _load_docx(file_bytes: bytes) -> list[DocumentSection]:
    # python-docx exposes each paragraph's style name (e.g. "Heading 1",
    # "Title"), which is a reliable structural signal — use it to group body
    # paragraphs under the heading they actually fall under.
    try:
        doc = DocxDocument(io.BytesIO(file_bytes))
    except Exception as exc:
        raise DocumentParsingError(f"Failed to parse DOCX: {exc}") from exc

    sections: list[DocumentSection] = []
    current_heading: str | None = None
    current_lines: list[str] = []

    def flush() -> None:
        text = "\n".join(current_lines).strip()
        if text:
            sections.append(DocumentSection(text=text, heading=current_heading))

    for paragraph in doc.paragraphs:
        style_name = paragraph.style.name if paragraph.style else ""
        is_heading = style_name.startswith("Heading") or style_name == "Title"
        if is_heading and paragraph.text.strip():
            flush()
            current_heading = paragraph.text.strip()
            current_lines = []
        else:
            current_lines.append(paragraph.text)
    flush()

    return sections


_MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+(.*)$")


def _load_text(file_bytes: bytes) -> list[DocumentSection]:
    # Plain .txt has no structure to detect. .md might use ATX headings
    # ("# Heading") — if we find any, section by them; otherwise fall back
    # to treating the whole file as one section.
    try:
        raw = file_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DocumentParsingError(f"Failed to decode text file: {exc}") from exc

    lines = raw.splitlines()
    if not any(_MARKDOWN_HEADING.match(line) for line in lines):
        text = raw.strip()
        return [DocumentSection(text=text)] if text else []

    sections: list[DocumentSection] = []
    current_heading: str | None = None
    current_lines: list[str] = []

    def flush() -> None:
        text = "\n".join(current_lines).strip()
        if text:
            sections.append(DocumentSection(text=text, heading=current_heading))

    for line in lines:
        match = _MARKDOWN_HEADING.match(line)
        if match:
            flush()
            current_heading = match.group(1).strip()
            current_lines = []
        else:
            current_lines.append(line)
    flush()

    return sections


# Maps a lowercase file extension to the loader responsible for it.
EXTENSION_LOADERS: dict[str, Callable[[bytes], list[DocumentSection]]] = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".txt": _load_text,
    ".md": _load_text,
}


def load_document(filename: str, file_bytes: bytes) -> list[DocumentSection]:
    """Extract structured sections from an uploaded file based on its extension.

    Raises:
        UnsupportedFileTypeError: if the extension has no registered loader.
        DocumentParsingError: if the file cannot be parsed or yields no text.
    """
    extension = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    loader = EXTENSION_LOADERS.get(extension)
    if loader is None:
        raise UnsupportedFileTypeError(
            f"No loader registered for '{extension}' files. "
            f"Supported types: {', '.join(EXTENSION_LOADERS)}"
        )

    sections = loader(file_bytes)
    if not sections:
        raise DocumentParsingError(f"'{filename}' contains no extractable text.")

    logger.info(
        "Loaded '%s' into %d section(s) (%d total characters)",
        filename,
        len(sections),
        sum(len(s.text) for s in sections),
    )
    return sections
