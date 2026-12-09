"""Document loading and manifest management for MIT Registrar sources."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.config import AppConfig, load_config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceMetadata:
    """Metadata entry describing an official MIT Registrar source."""

    source_id: str
    title: str
    url: str
    section: str
    filename: str
    accessed_date: str


@dataclass(frozen=True)
class LoadedDocument:
    """In-memory representation of a loaded source document and its metadata."""

    source_id: str
    title: str
    url: str
    section: str
    accessed_date: str
    filename: str
    content: str


def load_source_manifest(manifest_path: Path) -> list[SourceMetadata]:
    """Read and validate source_manifest.json."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Source manifest not found: {manifest_path}")

    raw_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources_raw = raw_data.get("sources")
    if not isinstance(sources_raw, list) or not sources_raw:
        raise ValueError(f"Manifest {manifest_path} must contain a non-empty 'sources' list.")

    sources: list[SourceMetadata] = []
    for item in sources_raw:
        sources.append(
            SourceMetadata(
                source_id=str(item["source_id"]).strip(),
                title=str(item["title"]).strip(),
                url=str(item["url"]).strip(),
                section=str(item["section"]).strip(),
                filename=str(item.get("filename", "")).strip(),
                accessed_date=str(item.get("accessed_date", "")).strip(),
            )
        )
    return sources


def load_documents(
    config: Optional[AppConfig] = None,
    ignore_missing: bool = False,
) -> list[LoadedDocument]:
    """Load all MIT Registrar documents defined in source_manifest.json.

    Args:
        config: Optional AppConfig. Loaded automatically if omitted.
        ignore_missing: If True, logs a warning and skips missing files;
            if False, raises FileNotFoundError when a manifest file is missing.

    Returns:
        List of LoadedDocument objects preserving metadata and source IDs.
    """
    cfg = config or load_config(require_api_key=False)
    if not cfg.documents_dir.exists():
        if ignore_missing:
            logger.warning("Documents directory does not exist: %s", cfg.documents_dir)
            return []
        raise FileNotFoundError(f"Documents directory not found: {cfg.documents_dir}")

    sources = load_source_manifest(cfg.manifest_path)
    documents: list[LoadedDocument] = []

    for source in sources:
        doc_path = cfg.documents_dir / source.filename
        if not source.filename or not doc_path.exists():
            message = f"Document file for {source.source_id} not found: {doc_path}"
            if ignore_missing:
                logger.warning(message)
                continue
            raise FileNotFoundError(message)

        content = doc_path.read_text(encoding="utf-8").strip()
        if not content:
            logger.warning("Document file %s (%s) is empty.", doc_path.name, source.source_id)

        documents.append(
            LoadedDocument(
                source_id=source.source_id,
                title=source.title,
                url=source.url,
                section=source.section,
                accessed_date=source.accessed_date,
                filename=source.filename,
                content=content,
            )
        )

    logger.info("Loaded %d source documents from %s", len(documents), cfg.documents_dir)
    return documents
