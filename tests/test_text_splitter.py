from app.ingestion.text_splitter import split_text


def test_short_text_returns_single_chunk() -> None:
    assert split_text("hello world", chunk_size=100, chunk_overlap=0) == ["hello world"]


def test_long_text_is_split_into_multiple_chunks() -> None:
    text = "word " * 500
    chunks = split_text(text, chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(chunk) <= 220 for chunk in chunks)  # allow slack for overlap stitching


def test_empty_text_returns_no_chunks() -> None:
    assert split_text("   ", chunk_size=100, chunk_overlap=0) == []
