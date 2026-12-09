"""Compare 100-word vs 200-word chunk sizes on the development question set."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chunking import chunk_documents  # noqa: E402
from src.config import load_config  # noqa: E402
from src.document_loader import load_documents  # noqa: E402
from src.evaluation import evaluate_retrieval_for_questions, load_questions  # noqa: E402
from src.retriever import TfidfRetriever  # noqa: E402


def run_chunk_comparison() -> pd.DataFrame:
    """Benchmark 100-word and 200-word chunking strategies on dev_questions.json."""
    config = load_config(require_api_key=False)
    documents = load_documents(config)
    dev_questions = load_questions(config.project_root / "tests" / "dev_questions.json")

    configs_to_test = [
        {"chunk_size": 100, "overlap": 20},
        {"chunk_size": 200, "overlap": 40},
    ]

    rows = []
    for item in configs_to_test:
        chunk_size = item["chunk_size"]
        overlap = item["overlap"]

        t0 = time.perf_counter()
        chunks = chunk_documents(documents, chunk_size=chunk_size, overlap=overlap)
        retriever = TfidfRetriever(
            chunks=chunks,
            default_top_k=config.top_k,
            default_threshold=config.similarity_threshold,
        )
        index_time_ms = (time.perf_counter() - t0) * 1000.0

        metrics = evaluate_retrieval_for_questions(
            retriever=retriever,
            questions=dev_questions,
            top_k=config.top_k,
            threshold=config.similarity_threshold,
        )

        rows.append(
            {
                "chunk_size_words": chunk_size,
                "overlap_words": overlap,
                "total_chunks": len(chunks),
                "index_time_ms": round(index_time_ms, 3),
                "avg_retrieval_time_ms": metrics["avg_latency_ms"],
                "avg_top_similarity_score": metrics["avg_top_score"],
                "expected_source_rate_pct": metrics["any_hit_rate"],
                "top_3_accuracy_pct": metrics["top_k_accuracy"],
                "mrr": metrics["mrr"],
            }
        )

    df = pd.DataFrame(rows)
    output_csv = config.evaluation_results_dir / "chunk_comparison.csv"
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8")

    print("\n=== Chunk Size Comparison (100-word vs 200-word) ===")
    print(df.to_string(index=False))
    print(
        "\nTrade-off summary:\n"
        "- 100-word chunks produce finer-grained passages with higher keyword density for specific\n"
        "  deadlines/fees, reducing noise in the LLM context window.\n"
        "- 200-word chunks preserve broader surrounding context and fewer total chunks, which can\n"
        "  help multi-sentence policies at the cost of slightly diluted TF-IDF scores.\n"
        f"Saved CSV report to: {output_csv}"
    )
    return df


if __name__ == "__main__":
    run_chunk_comparison()
