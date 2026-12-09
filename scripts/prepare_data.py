"""Prepare cleaned documents and chunked JSON artifacts (100-word and 200-word)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chunking import chunk_documents  # noqa: E402
from src.config import load_config, setup_logging  # noqa: E402
from src.document_loader import load_documents  # noqa: E402
from src.text_cleaner import clean_text  # noqa: E402


def main() -> None:
    setup_logging()
    config = load_config(require_api_key=False)
    documents = load_documents(config)

    config.processed_dir.mkdir(parents=True, exist_ok=True)

    cleaned_payload = [
        {
            "source_id": doc.source_id,
            "title": doc.title,
            "url": doc.url,
            "section": doc.section,
            "accessed_date": doc.accessed_date,
            "cleaned_text": clean_text(doc.content),
            "word_count": len(clean_text(doc.content).split()),
        }
        for doc in documents
    ]
    cleaned_path = config.processed_dir / "cleaned_documents.json"
    cleaned_path.write_text(json.dumps(cleaned_payload, indent=2) + "\n", encoding="utf-8")

    chunks_100 = [c.to_dict() for c in chunk_documents(documents, chunk_size=100, overlap=20)]
    chunks_200 = [c.to_dict() for c in chunk_documents(documents, chunk_size=200, overlap=40)]

    path_100 = config.processed_dir / "chunks_100.json"
    path_200 = config.processed_dir / "chunks_200.json"
    path_100.write_text(json.dumps(chunks_100, indent=2) + "\n", encoding="utf-8")
    path_200.write_text(json.dumps(chunks_200, indent=2) + "\n", encoding="utf-8")

    print(f"Prepared {len(documents)} MIT Registrar documents.")
    print(f"- Saved cleaned documents: {cleaned_path}")
    print(f"- Saved 100-word chunks ({len(chunks_100)} chunks): {path_100}")
    print(f"- Saved 200-word chunks ({len(chunks_200)} chunks): {path_200}")


if __name__ == "__main__":
    main()
