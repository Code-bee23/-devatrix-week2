"""End-to-end Retrieval-Augmented Generation (RAG) pipeline."""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

from src.citations import RAGResponse, validate_and_filter_citations
from src.config import AppConfig, ConfigurationError, load_config
from src.llm import GroqLLMClient, LLMGenerationError
from src.retriever import RetrievedChunk, TfidfRetriever

logger = logging.getLogger(__name__)

_INSUFFICIENT_EVIDENCE_MSG = (
    "I cannot answer that question because the available MIT Registrar documents "
    "do not contain sufficient relevant information."
)
_AMBIGUOUS_HINTS = (
    re.compile(r"^\s*(?:when\s+is\s+the\s+deadline|what\s+is\s+the\s+deadline)\s*\??\s*$", re.I),
    re.compile(r"^\s*(?:when\s+do\s+classes\s+start|when\s+are\s+finals)\s*\??\s*$", re.I),
    re.compile(r"^\s*(?:how\s+do\s+i\s+register|tell\s+me\s+about\s+dates)\s*\??\s*$", re.I),
)


class RAGPipeline:
    """Coordinates query validation, TF-IDF retrieval, Groq generation, and citation checks."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        retriever: Optional[TfidfRetriever] = None,
        llm_client: Optional[GroqLLMClient] = None,
    ) -> None:
        self.config = config or load_config(require_api_key=False)
        self.retriever = retriever or TfidfRetriever.from_config(self.config)
        self.llm_client = llm_client or GroqLLMClient(config=self.config)

    def _is_obviously_ambiguous(self, question: str) -> bool:
        """Detect underspecified queries missing term or topic context."""
        cleaned = question.strip()
        if len(cleaned.split()) <= 2:
            return True
        return any(pattern.match(cleaned) for pattern in _AMBIGUOUS_HINTS)

    def answer(
        self,
        question: str,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> RAGResponse:
        """Run the full RAG pipeline for a single user question."""
        cleaned_question = (question or "").strip()
        if not cleaned_question:
            return RAGResponse(
                question=question or "",
                answer="Please enter a non-empty question about MIT registration, academic calendar, or key dates.",
                supported=False,
                retrieved_documents=[],
                similarity_scores=[],
                citations=[],
                status="invalid_query",
                error="Empty question provided.",
            )

        retrieved: list[RetrievedChunk] = self.retriever.retrieve(
            query=cleaned_question,
            top_k=top_k or self.config.top_k,
            threshold=threshold if threshold is not None else self.config.similarity_threshold,
        )
        retrieved_dicts = [chunk.to_dict() for chunk in retrieved]
        scores = [chunk.similarity_score for chunk in retrieved]

        if not retrieved:
            logger.info("No chunks met similarity threshold for query: %s", cleaned_question)
            return RAGResponse(
                question=cleaned_question,
                answer=(
                    f"{_INSUFFICIENT_EVIDENCE_MSG} Please ask about MIT registration procedures, "
                    "the 2026-2027 academic calendar, or 2026-2027 key dates and deadlines."
                ),
                supported=False,
                retrieved_documents=[],
                similarity_scores=[],
                citations=[],
                status="insufficient_evidence",
                error=None,
            )

        if self._is_obviously_ambiguous(cleaned_question):
            return RAGResponse(
                question=cleaned_question,
                answer=(
                    "Your question is a bit ambiguous because MIT policies and deadlines vary by term "
                    "(Fall 2026, IAP 2027, Spring 2027, Summer 2027) or degree period "
                    "(September 2026, February 2027, June 2027). Please clarify which term, "
                    "process, or deadline you mean."
                ),
                supported=False,
                retrieved_documents=retrieved_dicts,
                similarity_scores=scores,
                citations=[],
                status="clarification_needed",
                error=None,
            )

        try:
            llm_result = self.llm_client.generate_answer(
                question=cleaned_question,
                retrieved_chunks=retrieved,
            )
        except ConfigurationError as exc:
            return RAGResponse(
                question=cleaned_question,
                answer="The assistant is not configured with a Groq API key yet.",
                supported=False,
                retrieved_documents=retrieved_dicts,
                similarity_scores=scores,
                citations=[],
                status="configuration_error",
                error=str(exc),
            )
        except LLMGenerationError as exc:
            return RAGResponse(
                question=cleaned_question,
                answer="Unable to generate a response right now due to an LLM service error.",
                supported=False,
                retrieved_documents=retrieved_dicts,
                similarity_scores=scores,
                citations=[],
                status="llm_error",
                error=str(exc),
            )

        if not llm_result.supported:
            return RAGResponse(
                question=cleaned_question,
                answer=llm_result.answer or _INSUFFICIENT_EVIDENCE_MSG,
                supported=False,
                retrieved_documents=retrieved_dicts,
                similarity_scores=scores,
                citations=[],
                status="unsupported_or_ambiguous",
                error=None,
            )

        verified_citations = validate_and_filter_citations(
            raw_citations=llm_result.citations,
            retrieved_chunks=retrieved,
        )

        # Fallback: if LLM claimed supported=True without any valid citation, attach top retrieved source
        # only? Wait: strict rule says "Never create a citation unless the corresponding retrieved chunk
        # actually exists" and "Validate the model output before returning it." If LLM gave 0 valid
        # citations while claiming supported=True, mark unsupported so hallucinated citations never pass!
        if not verified_citations:
            return RAGResponse(
                question=cleaned_question,
                answer=(
                    "I could not verify valid source citations from the retrieved MIT Registrar "
                    "excerpts to support an answer. Please rephrase or ask a more specific question."
                ),
                supported=False,
                retrieved_documents=retrieved_dicts,
                similarity_scores=scores,
                citations=[],
                status="citation_validation_failed",
                error="No valid citations matched retrieved chunks.",
            )

        return RAGResponse(
            question=cleaned_question,
            answer=llm_result.answer,
            supported=True,
            retrieved_documents=retrieved_dicts,
            similarity_scores=scores,
            citations=verified_citations,
            status="ok",
            error=None,
        )


_DEFAULT_PIPELINE: Optional[RAGPipeline] = None


def answer_question(
    question: str,
    pipeline: Optional[RAGPipeline] = None,
) -> dict[str, Any]:
    """Answer a user question using the RAG pipeline and return a serializable dictionary."""
    global _DEFAULT_PIPELINE
    if pipeline is None:
        if _DEFAULT_PIPELINE is None:
            _DEFAULT_PIPELINE = RAGPipeline()
        active_pipeline = _DEFAULT_PIPELINE
    else:
        active_pipeline = pipeline

    return active_pipeline.answer(question).model_dump()
