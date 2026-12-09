"""Tests for TF-IDF vectorization, cosine similarity ranking, and threshold filtering."""

from src.chunking import DocumentChunk
from src.config import load_config
from src.retriever import TfidfRetriever, retrieve_documents


def _sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(
            chunk_id="MIT_REG_001_CHUNK_001",
            source_id="MIT_REG_001",
            text="Online registration submitted after the first week of the term incurs a $50 late fee.",
            section="Registration",
            source_url="https://registrar.mit.edu/registration-academics/registration-info",
            title="Registration Information",
        ),
        DocumentChunk(
            chunk_id="MIT_CAL_001_CHUNK_001",
            source_id="MIT_CAL_001",
            text="Fall Term 2026 Registration Day is September 8, 2026 and classes start September 9, 2026.",
            section="Academic Calendar",
            source_url="https://registrar.mit.edu/calendar",
            title="Academic Calendar",
        ),
        DocumentChunk(
            chunk_id="MIT_KEY_001_CHUNK_001",
            source_id="MIT_KEY_001",
            text="Fall 2026 Add Date is October 9, 2026 and Drop Date is November 18, 2026.",
            section="Key Dates",
            source_url="https://registrar.mit.edu/calendar/key-dates",
            title="Key Dates",
        ),
        DocumentChunk(
            chunk_id="MIT_REG_001_CHUNK_002",
            source_id="MIT_REG_001",
            text="IAP enrollment is capped at a maximum limit of 12 units.",
            section="Registration",
            source_url="https://registrar.mit.edu/registration-academics/registration-info",
            title="Registration Information",
        ),
    ]


def test_tfidf_top_3_retrieval_and_ranking() -> None:
    retriever = TfidfRetriever(_sample_chunks(), default_top_k=3, default_threshold=0.05)
    hits = retriever.retrieve("What is the Fall 2026 Add Date and Drop Date?", top_k=3)

    assert 1 <= len(hits) <= 3
    assert hits[0].source_id == "MIT_KEY_001"
    assert hits[0].similarity_score >= hits[-1].similarity_score


def test_threshold_filtering_blocks_irrelevant_queries() -> None:
    retriever = TfidfRetriever(_sample_chunks(), default_top_k=3, default_threshold=0.15)
    hits = retriever.retrieve("What is the MIT dorm dining meal plan price?", threshold=0.15)
    assert hits == []


def test_empty_query_and_empty_collection_return_empty() -> None:
    retriever = TfidfRetriever(_sample_chunks())
    assert retriever.retrieve("") == []
    assert retriever.retrieve("   ") == []

    empty_retriever = TfidfRetriever([])
    assert empty_retriever.retrieve("Fall 2026 registration") == []


def test_retrieve_documents_helper_returns_expected_dict_keys() -> None:
    cfg = load_config(require_api_key=False)
    retriever = TfidfRetriever.from_config(cfg)
    results = retrieve_documents("Fall 2026 Add Date", top_k=3, threshold=0.05, retriever=retriever)

    assert len(results) >= 1
    first = results[0]
    assert set(["chunk_id", "source_id", "text", "similarity_score", "section", "source_url"]).issubset(
        first.keys()
    )
