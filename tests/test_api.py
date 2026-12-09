"""FastAPI endpoint tests using TestClient and mocked Groq responses."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app import create_app
from src.config import AppConfig, load_config
from src.llm import GroqLLMClient
from src.rag_pipeline import RAGPipeline
from src.retriever import TfidfRetriever


def _build_test_client(tmp_path) -> TestClient:
    base = load_config(require_api_key=False)
    cfg = AppConfig(
        groq_api_key="fake-api-key",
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
    retriever = TfidfRetriever.from_config(cfg)
    top_hit = retriever.retrieve("What is the Fall 2026 Add Date?")[0]

    mock_sdk = MagicMock()
    mock_sdk.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "answer": "Fall 2026 Add Date is Friday, October 9, 2026.",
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
                )
            )
        ]
    )

    pipeline = RAGPipeline(
        config=cfg,
        retriever=retriever,
        llm_client=GroqLLMClient(config=cfg, client=mock_sdk),
    )
    app = create_app(config=cfg, pipeline=pipeline)
    return TestClient(app)


def test_health_sources_stats_and_home_endpoints(tmp_path) -> None:
    client = _build_test_client(tmp_path)

    home_res = client.get("/")
    assert home_res.status_code == 200
    assert "University Information Assistant" in home_res.text

    health_res = client.get("/health")
    assert health_res.status_code == 200
    health_data = health_res.json()
    assert health_data["status"] == "healthy"
    assert health_data["documents_loaded"] == 3
    assert health_data["chunks_indexed"] > 0

    sources_res = client.get("/sources")
    assert sources_res.status_code == 200
    assert sources_res.json()["count"] == 3

    stats_res = client.get("/stats")
    assert stats_res.status_code == 200
    assert stats_res.json()["top_k"] == 3


def test_chat_endpoint_supported_and_unsupported(tmp_path) -> None:
    client = _build_test_client(tmp_path)

    ok_res = client.post("/chat", json={"question": "What is the Fall 2026 Add Date?"})
    assert ok_res.status_code == 200
    ok_data = ok_res.json()
    assert ok_data["supported"] is True
    assert len(ok_data["citations"]) == 1

    unsup_res = client.post("/chat", json={"question": "What is the MIT dorm meal plan fee?"})
    assert unsup_res.status_code == 200
    unsup_data = unsup_res.json()
    assert unsup_data["supported"] is False
    assert unsup_data["citations"] == []


def test_chat_endpoint_rejects_empty_question(tmp_path) -> None:
    client = _build_test_client(tmp_path)
    res = client.post("/chat", json={"question": "   "})
    assert res.status_code == 400
