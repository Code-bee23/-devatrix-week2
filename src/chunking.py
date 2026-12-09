"""Custom word-based document chunking with metadata preservation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from src.document_loader import LoadedDocument
from src.text_cleaner import clean_text


@dataclass(frozen=True)
class DocumentChunk:
    """A single chunk of document text with traceable source metadata."""

    chunk_id: str
    source_id: str
    text: str
    section: str
    source_url: str
    title: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return dictionary representation preserving required chunk schema."""
        return asdict(self)


def chunk_words(
    text: str,
    chunk_size: int = 100,
    overlap: int = 20,
) -> list[str]:
    """Split text into overlapping word windows.

    Args:
        text: Cleaned input text.
        chunk_size: Maximum number of words per chunk.
        overlap: Number of overlapping words between consecutive chunks.

    Returns:
        Ordered list of chunk text strings.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if overlap < 0:
        raise ValueError("overlap must be non-negative.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be strictly less than chunk_size.")

    cleaned = clean_text(text)
    if not cleaned:
        return []

    words = cleaned.split()
    if len(words) <= chunk_size:
        return [" ".join(words)]

    chunks: list[str] = []
    step = chunk_size - overlap
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += step

    return chunks


def chunk_document(
    document: LoadedDocument,
    chunk_size: int = 100,
    overlap: int = 20,
) -> list[DocumentChunk]:
    """Chunk a single LoadedDocument while preserving source metadata."""
    text_segments = chunk_words(document.content, chunk_size=chunk_size, overlap=overlap)
    result: list[DocumentChunk] = []

    for idx, segment in enumerate(text_segments, start=1):
        chunk_id = f"{document.source_id}_CHUNK_{idx:03d}"
        result.append(
            DocumentChunk(
                chunk_id=chunk_id,
                source_id=document.source_id,
                text=segment,
                section=document.section,
                source_url=document.url,
                title=document.title,
            )
        )

    return result


def chunk_documents(
    documents: list[LoadedDocument],
    chunk_size: int = 100,
    overlap: int = 20,
) -> list[DocumentChunk]:
    """Chunk a collection of documents into a flat list of DocumentChunk objects."""
    all_chunks: list[DocumentChunk] = []
    for doc in documents:
        all_chunks.extend(chunk_document(doc, chunk_size=chunk_size, overlap=overlap))
    return all_chunks
