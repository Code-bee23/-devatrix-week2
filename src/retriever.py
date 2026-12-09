"""TF-IDF + cosine similarity retrieval engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.chunking import DocumentChunk, chunk_documents
from src.config import AppConfig, load_config
from src.document_loader import load_documents
from src.vectorizer import TfidfChunkVectorizer


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved chunk paired with its cosine similarity score and metadata."""

    chunk_id: str
    source_id: str
    text: str
    similarity_score: float
    section: str
    source_url: str
    title: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize retrieved chunk to dictionary."""
        return asdict(self)


class TfidfRetriever:
    """In-memory CPU-only retriever using TF-IDF vectors and cosine similarity."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        default_top_k: int = 3,
        default_threshold: float = 0.10,
    ) -> None:
        self.chunks = chunks
        self.default_top_k = max(1, default_top_k)
        self.default_threshold = max(0.0, default_threshold)
        self.vectorizer = TfidfChunkVectorizer()
        self.vectorizer.fit_transform_chunks(chunks)

    @classmethod
    def from_config(cls, config: Optional[AppConfig] = None) -> "TfidfRetriever":
        """Build a TfidfRetriever directly from AppConfig and data/documents."""
        cfg = config or load_config(require_api_key=False)
        documents = load_documents(cfg, ignore_missing=False)
        chunks = chunk_documents(
            documents,
            chunk_size=cfg.chunk_size,
            overlap=cfg.chunk_overlap,
        )
        return cls(
            chunks=chunks,
            default_top_k=cfg.top_k,
            default_threshold=cfg.similarity_threshold,
        )

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> list[RetrievedChunk]:
        """Rank chunks by cosine similarity and return top_k meeting threshold."""
        if not query or not query.strip() or not self.chunks or not self.vectorizer.is_fitted:
            return []

        query_vec = self.vectorizer.transform_query(query)
        if query_vec is None or self.vectorizer.chunk_matrix is None:
            return []

        k = max(1, top_k if top_k is not None else self.default_top_k)
        min_score = max(0.0, threshold if threshold is not None else self.default_threshold)

        similarities = cosine_similarity(query_vec, self.vectorizer.chunk_matrix).flatten()
        if similarities.size == 0:
            return []

        ranked_indices = np.argsort(similarities)[::-1]
        results: list[RetrievedChunk] = []

        for idx in ranked_indices:
            score = float(similarities[idx])
            if score < min_score or score <= 0.0:
                break
            chunk = self.chunks[int(idx)]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    source_id=chunk.source_id,
                    text=chunk.text,
                    similarity_score=round(score, 4),
                    section=chunk.section,
                    source_url=chunk.source_url,
                    title=chunk.title,
                )
            )
            if len(results) >= k:
                break

        return results


_DEFAULT_RETRIEVER: Optional[TfidfRetriever] = None


def retrieve_documents(
    query: str,
    top_k: int = 3,
    threshold: Optional[float] = None,
    retriever: Optional[TfidfRetriever] = None,
) -> list[dict[str, Any]]:
    """Retrieve the top matching document chunks for a query.

    Returns a list of dictionaries containing chunk_id, source_id, text,
    similarity_score, section, source_url, and title.
    """
    global _DEFAULT_RETRIEVER

    if retriever is not None:
        active_retriever = retriever
    else:
        if _DEFAULT_RETRIEVER is None:
            _DEFAULT_RETRIEVER = TfidfRetriever.from_config()
        active_retriever = _DEFAULT_RETRIEVER

    effective_threshold = (
        threshold if threshold is not None else active_retriever.default_threshold
    )
    matches = active_retriever.retrieve(
        query=query,
        top_k=top_k,
        threshold=effective_threshold,
    )
    return [item.to_dict() for item in matches]
