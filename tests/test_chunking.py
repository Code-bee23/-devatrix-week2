"""Tests for document loading, text cleaning, chunking, and metadata preservation."""

import pytest

from src.chunking import chunk_document, chunk_documents, chunk_words
from src.config import load_config
from src.document_loader import LoadedDocument, load_documents
from src.text_cleaner import clean_text


def test_load_documents_reads_all_mit_sources() -> None:
    cfg = load_config(require_api_key=False)
    docs = load_documents(cfg)
    assert len(docs) == 3
    source_ids = {d.source_id for d in docs}
    assert source_ids == {"MIT_REG_001", "MIT_CAL_001", "MIT_KEY_001"}
    assert all(d.content for d in docs)
    assert all(d.url.startswith("https://registrar.mit.edu/") for d in docs)


def test_load_documents_handles_missing_file(tmp_path) -> None:
    cfg = load_config(require_api_key=False)
    bad_cfg = type(cfg)(
        **{
            **cfg.__dict__,
            "documents_dir": tmp_path / "missing_docs",
        }
    )
    assert load_documents(bad_cfg, ignore_missing=True) == []
    with pytest.raises(FileNotFoundError):
        load_documents(bad_cfg, ignore_missing=False)


def test_clean_text_preserves_dates_fees_and_normalizes_whitespace() -> None:
    raw = "Fall\u00a02026\r\n\r\n\r\nFee:   $50\t\tlate fee\u200b  (CI-H/HW)."
    cleaned = clean_text(raw)
    assert cleaned == "Fall 2026\n\nFee: $50 late fee (CI-H/HW)."


def test_chunk_words_100_and_200_sizes() -> None:
    sample_text = " ".join(f"word{i}" for i in range(260))

    chunks_100 = chunk_words(sample_text, chunk_size=100, overlap=20)
    chunks_200 = chunk_words(sample_text, chunk_size=200, overlap=40)

    assert len(chunks_100) == 3
    assert len(chunks_100[0].split()) == 100
    assert len(chunks_200) == 2
    assert len(chunks_200[0].split()) == 200
    # Verify 20-word overlap between chunk 0 and chunk 1
    assert chunks_100[0].split()[-20:] == chunks_100[1].split()[:20]


def test_chunk_preserves_required_metadata() -> None:
    doc = LoadedDocument(
        source_id="MIT_REG_001",
        title="MIT Registrar - Registration Information",
        url="https://registrar.mit.edu/registration-academics/registration-information",
        section="Registration Process",
        accessed_date="2026-12-09",
        filename="registration.txt",
        content=" ".join(f"token{i}" for i in range(130)),
    )
    chunks = chunk_document(doc, chunk_size=100, overlap=20)
    assert len(chunks) == 2
    for idx, chunk in enumerate(chunks, start=1):
        as_dict = chunk.to_dict()
        assert as_dict["chunk_id"] == f"MIT_REG_001_CHUNK_{idx:03d}"
        assert as_dict["source_id"] == "MIT_REG_001"
        assert as_dict["section"] == "Registration Process"
        assert as_dict["source_url"] == doc.url
        assert as_dict["text"]


def test_chunk_documents_on_real_corpus_produces_more_100_than_200_chunks() -> None:
    docs = load_documents(load_config(require_api_key=False))
    c100 = chunk_documents(docs, chunk_size=100, overlap=20)
    c200 = chunk_documents(docs, chunk_size=200, overlap=40)
    assert len(c100) > len(c200) >= 3
