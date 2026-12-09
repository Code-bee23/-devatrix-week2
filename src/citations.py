"""Pydantic models and strict citation validation for RAG outputs."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from pydantic import BaseModel, Field

from src.retriever import RetrievedChunk

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class Citation(BaseModel):
    """Verified source citation linked to an actual retrieved document chunk."""

    source_id: str
    chunk_id: str
    section: str
    source_url: str
    title: str = ""
    similarity_score: Optional[float] = None


class LLMGenerationResult(BaseModel):
    """Validated JSON structure parsed from the LLM response."""

    answer: str
    supported: bool
    citations: list[dict[str, Any]] = Field(default_factory=list)


class RAGResponse(BaseModel):
    """Complete structured output returned by the RAG pipeline."""

    question: str
    answer: str
    supported: bool
    retrieved_documents: list[dict[str, Any]] = Field(default_factory=list)
    similarity_scores: list[float] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    status: str = "ok"
    error: Optional[str] = None


def parse_llm_json_response(raw_text: str) -> LLMGenerationResult:
    """Parse raw LLM text into a validated LLMGenerationResult."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        raise ValueError("LLM returned an empty response.")

    if cleaned.startswith("```"):
        cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("LLM response did not contain valid JSON.")
        payload = json.loads(cleaned[start : end + 1])

    if not isinstance(payload, dict):
        raise ValueError("LLM JSON response must be a JSON object.")

    return LLMGenerationResult.model_validate(payload)


def validate_and_filter_citations(
    raw_citations: list[dict[str, Any]],
    retrieved_chunks: list[RetrievedChunk],
) -> list[Citation]:
    """Keep only citations that trace to real retrieved chunks and hydrate metadata.

    Never allows the LLM to fabricate chunk IDs, source IDs, or URLs.
    """
    if not raw_citations or not retrieved_chunks:
        return []

    by_chunk_id: dict[str, RetrievedChunk] = {c.chunk_id: c for c in retrieved_chunks}
    by_source_id: dict[str, RetrievedChunk] = {}
    for chunk in retrieved_chunks:
        if chunk.source_id not in by_source_id:
            by_source_id[chunk.source_id] = chunk

    verified: list[Citation] = []
    seen_keys: set[tuple[str, str]] = set()

    for item in raw_citations:
        if not isinstance(item, dict):
            continue

        chunk_id = str(item.get("chunk_id", "")).strip()
        source_id = str(item.get("source_id", "")).strip()

        matched_chunk: Optional[RetrievedChunk] = None
        if chunk_id and chunk_id in by_chunk_id:
            matched_chunk = by_chunk_id[chunk_id]
        elif source_id and source_id in by_source_id:
            matched_chunk = by_source_id[source_id]

        if matched_chunk is None:
            continue

        key = (matched_chunk.source_id, matched_chunk.chunk_id)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        verified.append(
            Citation(
                source_id=matched_chunk.source_id,
                chunk_id=matched_chunk.chunk_id,
                section=matched_chunk.section,
                source_url=matched_chunk.source_url,
                title=matched_chunk.title,
                similarity_score=matched_chunk.similarity_score,
            )
        )

    return verified
