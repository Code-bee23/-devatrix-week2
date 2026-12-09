"""Central configuration management for the University Information Assistant."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_SIMILARITY_THRESHOLD = 0.10
DEFAULT_TOP_K = 3
DEFAULT_CHUNK_SIZE = 100
DEFAULT_CHUNK_OVERLAP = 20
DEFAULT_LLM_TEMPERATURE = 0.0
DEFAULT_LLM_TIMEOUT_SECONDS = 30
_PLACEHOLDER_KEYS = {"", "your_groq_api_key_here", "replace_me"}


class ConfigurationError(RuntimeError):
    """Raised when required configuration or environment variables are invalid."""


@dataclass(frozen=True)
class AppConfig:
    """Application settings loaded from environment variables and project paths."""

    groq_api_key: Optional[str]
    groq_model: str
    similarity_threshold: float
    top_k: int
    chunk_size: int
    chunk_overlap: int
    llm_temperature: float
    llm_timeout_seconds: int
    project_root: Path
    data_dir: Path
    documents_dir: Path
    processed_dir: Path
    manifest_path: Path
    evaluation_results_dir: Path


def get_project_root() -> Path:
    """Return the repository root directory using pathlib."""
    return Path(__file__).resolve().parent.parent


def _parse_int_env(name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
        if value < minimum:
            raise ValueError
        return value
    except ValueError as exc:
        raise ConfigurationError(f"Invalid {name}='{raw}'. Expected an integer >= {minimum}.") from exc


def _parse_float_env(name: str, default: float, minimum: float = 0.0) -> float:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = float(raw)
        if value < minimum:
            raise ValueError
        return value
    except ValueError as exc:
        raise ConfigurationError(f"Invalid {name}='{raw}'. Expected a number >= {minimum}.") from exc


def load_config(require_api_key: bool = False, env_path: Optional[Path] = None) -> AppConfig:
    """Load environment variables from .env and return an AppConfig instance."""
    project_root = get_project_root()
    resolved_env_path = env_path or (project_root / ".env")
    if resolved_env_path.exists():
        load_dotenv(dotenv_path=resolved_env_path, override=False)

    raw_key = os.getenv("GROQ_API_KEY")
    api_key = raw_key.strip() if raw_key else None
    if api_key and api_key.lower() in _PLACEHOLDER_KEYS:
        api_key = None

    if require_api_key and not api_key:
        raise ConfigurationError(
            "GROQ_API_KEY is missing or invalid. Copy .env.example to .env and set "
            "a valid Groq API key from console.groq.com."
        )

    raw_model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip()
    groq_model = raw_model or DEFAULT_GROQ_MODEL

    chunk_size = _parse_int_env("CHUNK_SIZE", DEFAULT_CHUNK_SIZE, minimum=10)
    chunk_overlap = _parse_int_env("CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP, minimum=0)
    if chunk_overlap >= chunk_size:
        raise ConfigurationError(
            f"CHUNK_OVERLAP ({chunk_overlap}) must be smaller than CHUNK_SIZE ({chunk_size})."
        )

    data_dir = project_root / "data"
    return AppConfig(
        groq_api_key=api_key,
        groq_model=groq_model,
        similarity_threshold=_parse_float_env(
            "SIMILARITY_THRESHOLD", DEFAULT_SIMILARITY_THRESHOLD, minimum=0.0
        ),
        top_k=_parse_int_env("TOP_K", DEFAULT_TOP_K, minimum=1),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        llm_temperature=_parse_float_env("LLM_TEMPERATURE", DEFAULT_LLM_TEMPERATURE, minimum=0.0),
        llm_timeout_seconds=_parse_int_env(
            "LLM_TIMEOUT_SECONDS", DEFAULT_LLM_TIMEOUT_SECONDS, minimum=1
        ),
        project_root=project_root,
        data_dir=data_dir,
        documents_dir=data_dir / "documents",
        processed_dir=data_dir / "processed",
        manifest_path=data_dir / "source_manifest.json",
        evaluation_results_dir=project_root / "evaluation" / "results",
    )


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root logging with a clean, consistent format."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("mit_rag_assistant")
