"""Build and persist the TF-IDF retrieval index from configured chunk parameters."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, setup_logging  # noqa: E402
from src.retriever import TfidfRetriever  # noqa: E402


def main() -> None:
    setup_logging()
    config = load_config(require_api_key=False)
    retriever = TfidfRetriever.from_config(config)

    config.processed_dir.mkdir(parents=True, exist_ok=True)
    index_path = config.processed_dir / "tfidf_retriever.pkl"
    with index_path.open("wb") as handle:
        pickle.dump(retriever, handle)

    meta = {
        "chunk_count": len(retriever.chunks),
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "top_k": config.top_k,
        "similarity_threshold": config.similarity_threshold,
        "vocabulary_size": len(retriever.vectorizer.vectorizer.vocabulary_),
    }
    meta_path = config.processed_dir / "index_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"Built TF-IDF index with {meta['chunk_count']} chunks and {meta['vocabulary_size']} terms.")
    print(f"Saved index to {index_path}")

    sample_query = "What is the Fall 2026 Add Date?"
    hits = retriever.retrieve(sample_query)
    print(f"\nSanity check query: '{sample_query}' -> {len(hits)} hit(s)")
    for hit in hits:
        print(f"  - {hit.chunk_id} ({hit.source_id}) score={hit.similarity_score}")


if __name__ == "__main__":
    main()
