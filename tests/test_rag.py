"""Mocked unit tests for RAG pipeline, citation validation, and Groq error handling."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

from groq import APITimeoutError

from src.citations import validate_and_filter_citations
from src.config import AppConfig
from src.llm import GroqLLMClient
from src.rag_pipeline import RAGPipeline, answer_question
from src.retriever import RetrievedChunk, TfidfRetriever


def _make_test_config(tmp_path) -> AppConfig:
    from src.config import load_config

    base = load_config(require_api_key=False)
    return AppConfig(
        groq_api_key="fake-groq-key-for-unit-tests",
        groq_model="openai/gpt-oss-20b",
        similarity_threshold=0.10,
        top_k=3,
        chunk_size=100,
        chunk_overlap=20,
        llm_temperature=0.0,
        llm_timeout_seconds=10,
        project_root=base.project_root,
        data_dir=base.data_dir,
        documents_dir=base.documents_dir,
        processed_dir=tmp_path,
        manifest_path=base.manifest_path,
        evaluation_results_dir=tmp_path,
    )


def _mock_groq_response(payload: dict) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
    )


def test_citation_validation_filters_hallucinated_ids() -> None:
    retrieved = [
        RetrievedChunk(
            chunk_id="MIT_KEY_001_CHUNK_001",
            source_id="MIT_KEY_001",
            text="Fall 2026 Add Date is October 9, 2026.",
            similarity_score=0.45,
            section="Key Dates",
            source_url="https://registrar.mit.edu/calendar/key-dates",
            title="MIT Registrar - Current Key Dates (2026-2027)",
        )
    ]
    raw_citations = [
        {
            "source_id": "FAKE_SRC_999",
            "chunk_id": "FAKE_CHUNK_999",
            "section": "Invented",
            "source_url": "https://fake.example.com",
        },
        {
            "source_id": "MIT_KEY_001",
            "chunk_id": "MIT_KEY_001_CHUNK_001",
            "section": "Tampered",
            "source_url": "https://tampered.example.com",
        },
    ]

    verified = validate_and_filter_citations(raw_citations, retrieved)
    assert len(verified) == 1
    assert verified[0].source_id == "MIT_KEY_001"
    assert verified[0].source_url == "https://registrar.mit.edu/calendar/key-dates"
    assert verified[0].section == "Key Dates"


def test_rag_pipeline_supported_answer_with_mocked_groq(tmp_path) -> None:
    cfg = _make_test_config(tmp_path)
    retriever = TfidfRetriever.from_config(cfg)
    top_hit = retriever.retrieve("What is the Fall 2026 Add Date?")[0]

    mock_sdk = MagicMock()
    mock_sdk.chat.completions.create.return_value = _mock_groq_response(
        {
            "answer": "The Fall 2026 Add Date is Friday, October 9, 2026.",
            "supported": True,
            "citations": [
                {
                    "source_id": top_hit.source_id,
                    "chunk_id": top_hit.chunk_id,
                    "section": top_hit.section,
                    "source_url": top_hit.source_url,
                }
            ],
        }
    )

    llm_client = GroqLLMClient(config=cfg, client=mock_sdk)
    pipeline = RAGPipeline(config=cfg, retriever=retriever, llm_client=llm_client)

    result = answer_question("What is the Fall 2026 Add Date?", pipeline=pipeline)
    assert result["supported"] is True
    assert result["status"] == "ok"
    assert len(result["citations"]) == 1
    assert "October 9, 2026" in result["answer"]


def test_rag_pipeline_refuses_unsupported_without_calling_groq(tmp_path) -> None:
    cfg = _make_test_config(tmp_path)
    retriever = TfidfRetriever.from_config(cfg)
    mock_sdk = MagicMock()

    pipeline = RAGPipeline(
        config=cfg,
        retriever=retriever,
        llm_client=GroqLLMClient(config=cfg, client=mock_sdk),
    )

    resp = pipeline.answer("What is the annual MIT dorm meal plan cost?")
    mock_sdk.chat.completions.create.assert_not_called()
    assert resp.supported is False
    assert resp.status == "insufficient_evidence"
    assert resp.citations == []


def test_rag_pipeline_handles_ambiguous_question(tmp_path) -> None:
    cfg = _make_test_config(tmp_path)
    retriever = TfidfRetriever.from_config(cfg)
    mock_sdk = MagicMock()

    pipeline = RAGPipeline(
        config=cfg,
        retriever=retriever,
        llm_client=GroqLLMClient(config=cfg, client=mock_sdk),
    )

    resp = pipeline.answer("When is the deadline?")
    mock_sdk.chat.completions.create.assert_not_called()
    assert resp.supported is False
    assert resp.status == "clarification_needed"


def test_rag_pipeline_handles_groq_timeout_gracefully(tmp_path) -> None:
    cfg = _make_test_config(tmp_path)
    retriever = TfidfRetriever.from_config(cfg)
    mock_sdk = MagicMock()
    mock_sdk.chat.completions.create.side_effect = APITimeoutError(request=MagicMock())

    pipeline = RAGPipeline(
        config=cfg,
        retriever=retriever,
        llm_client=GroqLLMClient(config=cfg, client=mock_sdk),
    )

    resp = pipeline.answer("What happens if registration is submitted after the first week?")
    assert resp.supported is False
    assert resp.status == "llm_error"
    assert resp.error is not None
    assert "timed out" in resp.error.lower()
