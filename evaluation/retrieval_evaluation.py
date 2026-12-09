"""Retrieval evaluation: tune threshold on dev set, freeze config, evaluate held-out test set."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chunking import chunk_documents  # noqa: E402
from src.config import load_config  # noqa: E402
from src.document_loader import load_documents  # noqa: E402
from src.evaluation import (  # noqa: E402
    evaluate_retrieval_for_questions,
    load_questions,
    save_json_report,
)
from src.retriever import TfidfRetriever  # noqa: E402


def run_retrieval_evaluation() -> dict:
    """Compare thresholds on dev set, freeze best setting, and score held-out test set."""
    config = load_config(require_api_key=False)
    documents = load_documents(config)
    chunks = chunk_documents(
        documents,
        chunk_size=config.chunk_size,
        overlap=config.chunk_overlap,
    )
    retriever = TfidfRetriever(
        chunks=chunks,
        default_top_k=config.top_k,
        default_threshold=config.similarity_threshold,
    )

    dev_questions = load_questions(config.project_root / "tests" / "dev_questions.json")
    test_questions = load_questions(config.project_root / "tests" / "test_questions.json")

    candidate_thresholds = [0.05, 0.10, 0.15, 0.20]
    dev_tuning_rows = []
    best_threshold = config.similarity_threshold
    best_score_tuple = (-1.0, -1.0)

    for thresh in candidate_thresholds:
        res = evaluate_retrieval_for_questions(
            retriever=retriever,
            questions=dev_questions,
            top_k=config.top_k,
            threshold=thresh,
        )
        dev_tuning_rows.append(
            {
                "threshold": thresh,
                "top_k": config.top_k,
                "top_k_accuracy_pct": res["top_k_accuracy"],
                "any_hit_rate_pct": res["any_hit_rate"],
                "mrr": res["mrr"],
                "avg_top_score": res["avg_top_score"],
                "avg_latency_ms": res["avg_latency_ms"],
            }
        )
        score_tuple = (res["top_k_accuracy"], res["mrr"])
        if score_tuple > best_score_tuple:
            best_score_tuple = score_tuple
            best_threshold = thresh

    # Freeze chosen threshold and evaluate held-out answerable questions + check unsupported score behavior
    held_out_eval = evaluate_retrieval_for_questions(
        retriever=retriever,
        questions=test_questions,
        top_k=config.top_k,
        threshold=best_threshold,
    )

    unsupported_checks = []
    for item in test_questions:
        if not item.expected_source_ids:
            hits = retriever.retrieve(item.question, top_k=config.top_k, threshold=best_threshold)
            unsupported_checks.append(
                {
                    "question_id": item.question_id,
                    "question": item.question,
                    "expected_behavior": item.expected_behavior,
                    "retrieved_count_above_threshold": len(hits),
                    "max_similarity_score": hits[0].similarity_score if hits else 0.0,
                }
            )

    dev_df = pd.DataFrame(dev_tuning_rows)
    test_details_df = pd.DataFrame(held_out_eval["details"])

    dev_csv = config.evaluation_results_dir / "retrieval_dev_tuning.csv"
    test_csv = config.evaluation_results_dir / "retrieval_test_results.csv"
    report_json = config.evaluation_results_dir / "retrieval_evaluation.json"

    dev_df.to_csv(dev_csv, index=False, encoding="utf-8")
    test_details_df.to_csv(test_csv, index=False, encoding="utf-8")

    payload = {
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "top_k": config.top_k,
        "frozen_threshold": best_threshold,
        "dev_threshold_comparison": dev_tuning_rows,
        "held_out_answerable_metrics": held_out_eval,
        "held_out_non_answerable_retrieval_checks": unsupported_checks,
    }
    save_json_report(payload, report_json)

    print("\n=== Development Set Threshold Tuning ===")
    print(dev_df.to_string(index=False))
    print(f"\nFrozen similarity threshold: {best_threshold}")
    print("\n=== Held-Out Test Set Retrieval Metrics (Answerable Questions) ===")
    print(
        f"Top-{config.top_k} Accuracy: {held_out_eval['top_k_accuracy']}% | "
        f"Any-Hit Rate: {held_out_eval['any_hit_rate']}% | "
        f"MRR: {held_out_eval['mrr']} | "
        f"Avg Latency: {held_out_eval['avg_latency_ms']} ms"
    )
    print(f"Saved reports to {dev_csv}, {test_csv}, and {report_json}")
    return payload


if __name__ == "__main__":
    run_retrieval_evaluation()
