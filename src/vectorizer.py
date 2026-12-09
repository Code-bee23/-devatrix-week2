"""TF-IDF vectorization wrapper using scikit-learn for CPU-only retrieval."""

from __future__ import annotations

from typing import Optional

from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer

from src.chunking import DocumentChunk


class TfidfChunkVectorizer:
    """Fits a TF-IDF vocabulary on document chunks and transforms queries."""

    def __init__(
        self,
        ngram_range: tuple[int, int] = (1, 2),
        stop_words: Optional[str] = "english",
        sublinear_tf: bool = True,
    ) -> None:
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=ngram_range,
            stop_words=stop_words,
            sublinear_tf=sublinear_tf,
        )
        self.is_fitted = False
        self.chunk_matrix: Optional[spmatrix] = None

    def fit_transform_chunks(self, chunks: list[DocumentChunk]) -> Optional[spmatrix]:
        """Fit TF-IDF on chunk texts and return the sparse document-term matrix."""
        if not chunks:
            self.is_fitted = False
            self.chunk_matrix = None
            return None

        texts = [chunk.text for chunk in chunks]
        if not any(t.strip() for t in texts):
            self.is_fitted = False
            self.chunk_matrix = None
            return None

        try:
            self.chunk_matrix = self.vectorizer.fit_transform(texts)
            self.is_fitted = True
        except ValueError:
            # Empty vocabulary (e.g., all stop words)
            self.is_fitted = False
            self.chunk_matrix = None
        return self.chunk_matrix

    def transform_query(self, query: str) -> Optional[spmatrix]:
        """Transform a user query string into a TF-IDF vector."""
        if not self.is_fitted or not query or not query.strip():
            return None
        return self.vectorizer.transform([query.strip()])
