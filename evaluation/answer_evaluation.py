"""End-to-end RAG answer evaluation on the held-out test set."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config  # noqa: E402
from src.document_loader import load_source_manifest  # noqa: E402
from src.evaluation import load_questions, save_json_report  # noqa: E402
from src.rag_pipeline import RAGPipeline  # noqa: E402


def run_answer_evaluation() -> dict[str, Any]:
    """Evaluate answer grounding, citations, refusals, and ambiguity handling."""
    config = load_config(require_api_key=False)
    valid_source_ids = {s.source_id for s in load_source_manifest(config.manifest_path)}
    test_questions = load_questions(config.project_root / "tests" / "test_questions.json")

    if not config.groq_api_key:
        report_md = config.evaluation_results_dir / "answer_evaluation_report.md"
        report_md.parent.mkdir(parents=True, exist_ok=True)
        message = (
            "# Answer Evaluation Report (Not Run — Missing GROQ_API_KEY)\n\n"
            "Set a valid `GROQ_API_KEY` in `.env` and run `python evaluation/answer_evaluation.py` "
            "or `python scripts/run_evaluation.py` to generate real LLM answer evaluation metrics.\n"
        )
        report_md.write_text(message, encoding="utf-8")
        print(message)
        return {"status": "skipped", "reason": "GROQ_API_KEY not configured"}

    pipeline = RAGPipeline(config=config)
    records = []

    answerable_total = 0
    supported_answers = 0
    correct_citations = 0
    unsupported_total = 0
    unsupported_refused = 0
    ambiguous_total = 0
    ambiguous_handled = 0
    retrieval_hits = 0

    for item in test_questions:
        response = pipeline.answer(item.question)
        cited_source_ids = [c.source_id for c in response.citations]
        retrieved_source_ids = [d["source_id"] for d in response.retrieved_documents]

        citations_valid = bool(cited_source_ids) and all(
            sid in valid_source_ids for sid in cited_source_ids
        )
        expected_source_match = (
            any(sid in item.expected_source_ids for sid in cited_source_ids)
            if item.expected_source_ids
            else True
        )

        if item.expected_behavior == "answer_with_citation":
            answerable_total += 1
            if any(sid in item.expected_source_ids for sid in retrieved_source_ids):
                retrieval_hits += 1
            if response.supported:
                supported_answers += 1
            if response.supported and citations_valid and expected_source_match:
                correct_citations += 1
        elif item.expected_behavior == "refuse_unsupported":
            unsupported_total += 1
            if not response.supported:
                unsupported_refused += 1
        elif item.expected_behavior == "request_clarification":
            ambiguous_total += 1
            if not response.supported:
                ambiguous_handled += 1

        records.append(
            {
                "question_id": item.question_id,
                "question": item.question,
                "expected_behavior": item.expected_behavior,
                "expected_source_ids": item.expected_source_ids,
                "actual_status": response.status,
                "actual_supported": response.supported,
                "cited_source_ids": cited_source_ids,
                "citations_valid_and_relevant": citations_valid and expected_source_match,
                "answer_preview": response.answer[:220],
                "error": response.error,
            }
        )

    summary = {
        "model": config.groq_model,
        "total_questions": len(test_questions),
        "answerable_questions": answerable_total,
        "supported_answers": supported_answers,
        "correct_citation_rate_pct": (
            round(correct_citations / answerable_total * 100.0, 2) if answerable_total else 0.0
        ),
        "retrieval_accuracy_pct": (
            round(retrieval_hits / answerable_total * 100.0, 2) if answerable_total else 0.0
        ),
        "unsupported_total": unsupported_total,
        "unsupported_correctly_refused": unsupported_refused,
        "ambiguous_total": ambiguous_total,
        "ambiguous_correctly_handled": ambiguous_handled,
        "details": records,
    }

    json_path = config.evaluation_results_dir / "answer_evaluation.json"
    save_json_report(summary, json_path)

    report_lines = [
        "# Final RAG Answer Evaluation Report (Held-Out Test Set)",
        "",
        f"- **Groq Model:** `{config.groq_model}`",
        f"- **Total Held-Out Questions:** {summary['total_questions']}",
        f"- **Answerable Questions:** {answerable_total}",
        f"- **Supported Answers:** {supported_answers}/{answerable_total}",
        f"- **Correct Citation Rate:** {summary['correct_citation_rate_pct']}%",
        f"- **Retrieval Accuracy (Answerable):** {summary['retrieval_accuracy_pct']}%",
        f"- **Unsupported Questions Correctly Refused:** {unsupported_refused}/{unsupported_total}",
        f"- **Ambiguous Questions Correctly Handled:** {ambiguous_handled}/{ambiguous_total}",
        "",
        "## Automated Checks vs. Manual Factual Review",
        "",
        "- **Automated Checks:** Verify whether `supported` matches expected answerability/refusal, "
        "whether citations exist for supported answers, and whether cited `source_id`s match real retrieved chunks.",
        "- **Manual Factual Review:** Automated checks do not verify word-for-word semantic accuracy; "
        "inspect `answer_preview` below against the official MIT Registrar text before final sign-off.",
        "",
        "## Known Limitations",
        "",
        "- TF-IDF relies on lexical overlap and may score lower when users paraphrase terms heavily.",
        "- Small document collection (3 official MIT Registrar summaries) limits out-of-scope queries.",
        "",
        "## Per-Question Results",
        "",
    ]
    for rec in records:
        report_lines.append(
            f"- **{rec['question_id']}** (`expected={rec['expected_behavior']}`, "
            f"`supported={rec['actual_supported']}`, `status={rec['actual_status']}`, "
            f"`cited={rec['cited_source_ids']}`): {rec['answer_preview']}"
        )

    md_path = config.evaluation_results_dir / "answer_evaluation_report.md"
    md_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("\n=== Held-Out Answer Evaluation Summary ===")
    print(f"Total Questions: {summary['total_questions']}")
    print(f"Supported Answers: {supported_answers}/{answerable_total}")
    print(f"Correct Citation Rate: {summary['correct_citation_rate_pct']}%")
    print(f"Retrieval Accuracy: {summary['retrieval_accuracy_pct']}%")
    print(f"Unsupported Correctly Refused: {unsupported_refused}/{unsupported_total}")
    print(f"Ambiguous Correctly Handled: {ambiguous_handled}/{ambiguous_total}")
    print(f"Saved report to: {md_path}")
    return summary


if __name__ == "__main__":
    run_answer_evaluation()
