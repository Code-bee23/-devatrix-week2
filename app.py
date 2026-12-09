"""FastAPI backend for the University Information Assistant (MIT Registrar RAG)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.citations import Citation
from src.config import AppConfig, load_config, setup_logging
from src.document_loader import load_documents, load_source_manifest
from src.rag_pipeline import RAGPipeline

setup_logging()
logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    """Request body for POST /chat."""

    question: str = Field(..., min_length=1, max_length=1000, description="User question text.")


class ChatResponse(BaseModel):
    """Response body for POST /chat."""

    question: str
    answer: str
    supported: bool
    citations: list[Citation] = Field(default_factory=list)
    retrieved_documents: list[dict[str, Any]] = Field(default_factory=list)
    similarity_scores: list[float] = Field(default_factory=list)
    status: str
    error: Optional[str] = None


class HealthResponse(BaseModel):
    """Response body for GET /health."""

    status: str
    model: str
    documents_loaded: int
    chunks_indexed: int
    groq_configured: bool


class StatsResponse(BaseModel):
    """Response body for GET /stats."""

    document_count: int
    chunk_count: int
    chunk_size: int
    chunk_overlap: int
    top_k: int
    similarity_threshold: float
    groq_model: str


def create_app(
    config: Optional[AppConfig] = None,
    pipeline: Optional[RAGPipeline] = None,
) -> FastAPI:
    """Build and configure the FastAPI application."""
    cfg = config or load_config(require_api_key=False)
    app_instance = FastAPI(
        title="University Information Assistant",
        description="RAG-based MIT Registrar Q&A API using TF-IDF retrieval and Groq LLM.",
        version="1.0.0",
    )

    static_dir: Path = cfg.project_root / "static"
    templates_dir: Path = cfg.project_root / "templates"
    if static_dir.exists():
        app_instance.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    templates = Jinja2Templates(directory=str(templates_dir))

    app_instance.state.config = cfg
    app_instance.state.pipeline = pipeline

    def get_pipeline() -> RAGPipeline:
        if app_instance.state.pipeline is None:
            app_instance.state.pipeline = RAGPipeline(config=cfg)
        return app_instance.state.pipeline

    @app_instance.get("/", response_class=HTMLResponse)
    async def render_home(request: Request) -> HTMLResponse:
        """Render the ChatGPT-style chatbot interface."""
        return templates.TemplateResponse(request, "index.html", {})

    @app_instance.get("/health", response_model=HealthResponse)
    async def health_check() -> HealthResponse:
        """Return backend health and index readiness status."""
        active_pipeline = get_pipeline()
        docs = load_documents(cfg, ignore_missing=True)
        return HealthResponse(
            status="healthy",
            model=cfg.groq_model,
            documents_loaded=len(docs),
            chunks_indexed=len(active_pipeline.retriever.chunks),
            groq_configured=bool(cfg.groq_api_key),
        )

    @app_instance.post("/chat", response_model=ChatResponse)
    async def chat_endpoint(payload: ChatRequest) -> ChatResponse:
        """Process a user question through the RAG pipeline."""
        cleaned = payload.question.strip()
        if not cleaned:
            raise HTTPException(status_code=400, detail="Question must not be empty.")

        active_pipeline = get_pipeline()
        result = active_pipeline.answer(cleaned)

        if result.status == "configuration_error":
            raise HTTPException(status_code=503, detail=result.error or "LLM configuration error.")

        return ChatResponse(
            question=result.question,
            answer=result.answer,
            supported=result.supported,
            citations=result.citations,
            retrieved_documents=result.retrieved_documents,
            similarity_scores=result.similarity_scores,
            status=result.status,
            error=result.error,
        )

    @app_instance.get("/sources")
    async def list_sources() -> dict[str, Any]:
        """Return the official MIT Registrar document sources."""
        try:
            sources = load_source_manifest(cfg.manifest_path)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {
            "count": len(sources),
            "sources": [
                {
                    "source_id": s.source_id,
                    "title": s.title,
                    "url": s.url,
                    "section": s.section,
                    "accessed_date": s.accessed_date,
                }
                for s in sources
            ],
        }

    @app_instance.get("/stats", response_model=StatsResponse)
    async def get_stats() -> StatsResponse:
        """Return document, chunk, and retrieval configuration statistics."""
        active_pipeline = get_pipeline()
        docs = load_documents(cfg, ignore_missing=True)
        return StatsResponse(
            document_count=len(docs),
            chunk_count=len(active_pipeline.retriever.chunks),
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            top_k=cfg.top_k,
            similarity_threshold=cfg.similarity_threshold,
            groq_model=cfg.groq_model,
        )

    return app_instance


app = create_app()
