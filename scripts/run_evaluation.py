"""Run the full evaluation pipeline: chunk comparison, retrieval tuning, and answer evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.answer_evaluation import run_answer_evaluation  # noqa: E402
from evaluation.chunk_comparison import run_chunk_comparison  # noqa: E402
from evaluation.retrieval_evaluation import run_retrieval_evaluation  # noqa: E402
from src.config import setup_logging  # noqa: E402


def main() -> None:
    setup_logging()
    print("Step 1/3: Running chunk size comparison (100-word vs 200-word)...")
    run_chunk_comparison()

    print("\nStep 2/3: Running retrieval evaluation (dev tuning -> held-out test)...")
    run_retrieval_evaluation()

    print("\nStep 3/3: Running end-to-end answer evaluation...")
    run_answer_evaluation()


if __name__ == "__main__":
    main()
