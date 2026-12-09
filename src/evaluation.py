"""Shared evaluation utilities for retrieval and RAG answer scoring."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.retriever import TfidfRetriever


@dataclass(frozen=True)
class EvaluationQuestion:
    """Single benchmark question with expected source IDs and expected behavior."""

    question_id: str
    question: str
    expected_source_ids: list[str]
    expected_behavior: str


def load_questions(json_path: Path) -> list[EvaluationQuestion]:
    """Load evaluation questions from a JSON file."""
    if not json_path.exists():
        raise FileNotFoundError(f"Question dataset not found: {json_path}")

    raw_items = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list):
        raise ValueError(f"Expected list in {json_path}")

    return [
        EvaluationQuestion(
            question_id=str(item["question_id"]).strip(),
            question=str(item["question"]).strip(),
            expected_source_ids=[str(s).strip() for s in item.get("expected_source_ids", [])],
            expected_behavior=str(item.get("expected_behavior", "answer_with_citation")).strip(),
        )
        for item in raw_items
    ]


def evaluate_retrieval_for_questions(
    retriever: TfidfRetriever,
    questions: list[EvaluationQuestion],
    top_k: int = 3,
    threshold: float = 0.10,
) -> dict[str, Any]:
    """Evaluate retrieval accuracy, MRR, scores, and latency on answerable questions."""
    answerable = [q for q in questions if q.expected_source_ids]
    per_question: list[dict[str, Any]] = []
    top_k_hits = 0
    any_hit_count = 0
    reciprocal_ranks: list[float] = []
    all_top_scores: list[float] = []
    latencies_ms: list[float] = []

    for item in answerable:
        start = time.perf_counter()
        results = retriever.retrieve(item.question, top_k=top_k, threshold=threshold)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        latencies_ms.append(elapsed_ms)

        retrieved_source_ids = [r.source_id for r in results]
        expected_set = set(item.expected_source_ids)

        hit_top_k = any(src in expected_set for src in retrieved_source_ids)
        if hit_top_k:
            top_k_hits += 1

        # Also check full ranking (threshold=0.0, top_k=len(chunks)) to compute overall presence
        all_ranked = retriever.retrieve(
            item.question,
            top_k=max(1, len(retriever.chunks)),
            threshold=0.0,
        )
        all_source_ids = [r.source_id for r in all_ranked]
        present_anywhere = any(src in expected_set for src in all_source_ids)
        if present_anywhere:
            any_hit_count += 1

        rr = 0.0
        for rank, src_id in enumerate(retrieved_source_ids, start=1):
            if src_id in expected_set:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

        top_score = results[0].similarity_score if results else 0.0
        all_top_scores.append(top_score)

        per_question.append(
            {
                "question_id": item.question_id,
                "question": item.question,
                "expected_source_ids": item.expected_source_ids,
                "retrieved_source_ids": retrieved_source_ids,
                "top_score": top_score,
                "hit_in_top_k": hit_top_k,
                "present_anywhere": present_anywhere,
                "reciprocal_rank": round(rr, 4),
                "latency_ms": round(elapsed_ms, 3),
            }
        )

    total = len(answerable)
    return {
        "total_answerable": total,
        "top_k": top_k,
        "threshold": threshold,
        "top_k_accuracy": round((top_k_hits / total) * 100.0, 2) if total else 0.0,
        "any_hit_rate": round((any_hit_count / total) * 100.0, 2) if total else 0.0,
        "mrr": round(sum(reciprocal_ranks) / total, 4) if total else 0.0,
        "avg_top_score": round(sum(all_top_scores) / total, 4) if total else 0.0,
        "avg_latency_ms": round(sum(latencies_ms) / total, 3) if total else 0.0,
        "details": per_question,
    }


def save_json_report(data: dict[str, Any], path: Path) -> Path:
    """Save a dictionary report as formatted UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def dataclass_list_to_dicts(items: list[Any]) -> list[dict[str, Any]]:
    """Convert dataclass instances to dictionaries."""
    return [asdict(item) for item in items]
