# University Information Assistant — Retrieval-Augmented Generation (RAG)

**Devatrix Technologies AI Engineer & Forward Deployed Engineer Fellowship — Week 2 Assignment**

---

## 1. Project Overview

**University Information Assistant** is a local, CPU-only Retrieval-Augmented Generation (RAG) web application that answers student and staff questions about MIT registration procedures, the 2026–2027 academic calendar, and official key dates. Rather than relying on unconstrained LLM memory, it retrieves relevant passages from verified MIT Registrar documents using **TF-IDF** and **cosine similarity**, generates answers strictly from retrieved evidence via the **Groq API**, and verifies every citation before displaying it in a ChatGPT-style web interface.

---

## 2. Problem Statement

General-purpose LLMs frequently hallucinate university deadlines, late fees, and policy details—or answer out-of-date dates from pretraining data without citing sources. For university advising and registrar support, hallucinated dates can cause missed registration or graduation deadlines. This project solves that problem by grounding every response in an explicit, traceable collection of official MIT Registrar documents and refusing to answer when evidence is missing or ambiguous.

---

## 3. Project Objectives

- Retrieve relevant excerpts from fixed MIT Registrar sources using CPU-only TF-IDF indexing.
- Generate concise answers strictly from retrieved evidence via Groq.
- Attach verified source citations (`source_id`, `chunk_id`, `section`, official URL, similarity score).
- Refuse unsupported questions and ask for clarification on ambiguous queries.
- Evaluate chunking strategies (`100` vs `200` words), retrieval accuracy/MRR, and answer faithfulness.

---

## 4. Features

- **CPU-Only Local Retrieval:** Uses `scikit-learn` `TfidfVectorizer` + cosine similarity with configurable `TOP_K` and `SIMILARITY_THRESHOLD` (no GPU, paid embedding API, or external vector DB required).
- **Custom Word-Based Chunking:** Supports configurable `CHUNK_SIZE` and `CHUNK_OVERLAP` while preserving source metadata.
- **Strict Grounding & Citation Validation:** Re-validates every LLM citation against actual retrieved chunks so the model cannot fabricate URLs or IDs.
- **FastAPI Backend + Responsive Web UI:** Serves `GET /`, `GET /health`, `POST /chat`, `GET /sources`, and `GET /stats` alongside a clean vanilla HTML/CSS/JS chat interface.
- **Comprehensive Evaluation & Offline Pytest Suite:** Includes 10 development questions, 10 held-out test questions, chunk comparison, retrieval tuning, and mocked unit tests.

---

## 5. Technology Stack

- **Backend:** Python 3.11+, FastAPI, Uvicorn, Pydantic, Jinja2
- **RAG & Retrieval:** scikit-learn (`TfidfVectorizer`, `cosine_similarity`), NumPy, pandas
- **LLM:** Groq Python SDK (`groq`) with configurable `GROQ_MODEL` (default `openai/gpt-oss-20b`)
- **Frontend:** HTML5, CSS3, Vanilla JavaScript
- **Testing & Config:** `pytest`, `httpx`, `python-dotenv`

---

## 6. RAG Architecture

```mermaid
flowchart TD
    Q["User Question"] --> V["Query Validation"]
    V --> TF["TF-IDF Vectorization"]
    TF --> CS["Cosine Similarity Ranking"]
    CS --> TK["Top-K (3) Retrieval"]
    TK --> TH{"Score >= Threshold?"}
    TH -- "No" --> REF["Refusal: Insufficient Evidence"]
    TH -- "Yes" --> AMB{"Ambiguous Query?"}
    AMB -- "Yes" --> CLAR["Ask for Clarification"]
    AMB -- "No" --> LLM["Groq LLM (Evidence-Only Prompt)"]
    LLM --> CIT["Citation Validation vs Retrieved Chunks"]
    CIT -- "Valid" --> ANS["Final Grounded Answer + Citations"]
    CIT -- "Invalid" --> REF
```

---

## 7. Project Folder Structure

```text
devatrix-week2/
├── data/
│   ├── documents/
│   │   ├── registration.txt
│   │   ├── academic_calendar.txt
│   │   └── key_dates.txt
│   ├── processed/
│   │   └── .gitkeep
│   └── source_manifest.json
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── document_loader.py
│   ├── text_cleaner.py
│   ├── chunking.py
│   ├── vectorizer.py
│   ├── retriever.py
│   ├── llm.py
│   ├── prompts.py
│   ├── rag_pipeline.py
│   ├── citations.py
│   └── evaluation.py
├── tests/
│   ├── __init__.py
│   ├── dev_questions.json
│   ├── test_questions.json
│   ├── test_chunking.py
│   ├── test_retriever.py
│   ├── test_rag.py
│   └── test_api.py
├── evaluation/
│   ├── chunk_comparison.py
│   ├── retrieval_evaluation.py
│   ├── answer_evaluation.py
│   └── results/
│       └── .gitkeep
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── script.js
│   └── images/
│       └── .gitkeep
├── templates/
│   └── index.html
├── scripts/
│   ├── prepare_data.py
│   ├── build_index.py
│   └── run_evaluation.py
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 8. How Retrieval, Similarity & Chunking Work

### How TF-IDF Works
**Term Frequency–Inverse Document Frequency (TF-IDF)** converts each document chunk and user query into sparse numeric vectors. Words that appear frequently in a specific chunk (e.g., `"Drop Date"`, `"$50 late fee"`, `"IAP"`) receive higher weight, while common words appearing across all chunks receive lower weight. Using unigrams and bigrams (`ngram_range=(1, 2)`) helps match exact academic phrases like `"Fall 2026"` or `"Spring Break"`.

### How Cosine Similarity Works
**Cosine similarity** measures the cosine of the angle between the query TF-IDF vector and each chunk vector on a scale from `0.0` (no lexical overlap) to `1.0` (identical direction). Chunks scoring below `SIMILARITY_THRESHOLD` are discarded before calling the LLM, preventing irrelevant chunks from triggering false answers.

### How Document Chunking & 100-Word vs. 200-Word Comparison Work
`src/chunking.py` splits cleaned text into sliding word windows with overlap (`CHUNK_OVERLAP`) so facts spanning chunk boundaries are not cut in half. Each chunk keeps its `chunk_id`, `source_id`, `section`, `title`, and `source_url`.
- **100-word chunks (20-word overlap):** Higher lexical precision for targeted facts (specific dates/fees) and cleaner LLM context.
- **200-word chunks (40-word overlap):** Fewer total chunks and broader policy context, at the risk of slightly diluted TF-IDF scores for single-sentence questions.

---

## 9. Data Sources and Attribution

All facts, dates, and fees are sourced from official MIT Registrar pages recorded in `data/source_manifest.json` (accessed `2026-12-09`):

| Source ID | Title | Official URL |
| --- | --- | --- |
| `MIT_REG_001` | MIT Registrar - Registration Information | https://registrar.mit.edu/registration-academics/registration-info |
| `MIT_CAL_001` | MIT Registrar - Academic Calendar (2026-2027) | https://registrar.mit.edu/calendar |
| `MIT_KEY_001` | MIT Registrar - Current Key Dates (2026-2027) | https://registrar.mit.edu/calendar/key-dates |

---

## 10. Installation & Setup (Windows PowerShell)

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env` and add your Groq API key from [console.groq.com](https://console.groq.com):
   ```dotenv
   GROQ_API_KEY=your_groq_api_key_here
   GROQ_MODEL=openai/gpt-oss-20b
   SIMILARITY_THRESHOLD=0.10
   TOP_K=3
   CHUNK_SIZE=100
   CHUNK_OVERLAP=20
   ```
   *(You can swap `GROQ_MODEL` to any model active on your Groq account.)*

---

## 11. Running the Application, Tests, and Evaluation

- **Prepare cleaned documents and chunk artifacts:**
  ```powershell
  python scripts/prepare_data.py
  ```
- **Build the TF-IDF index and run a sanity query:**
  ```powershell
  python scripts/build_index.py
  ```
- **Run the FastAPI web app + Chatbot UI:**
  ```powershell
  uvicorn app:app --reload
  ```
  Then open `http://127.0.0.1:8000` in your browser.
- **Run automated unit tests (offline, mocked Groq):**
  ```powershell
  pytest -v
  ```
- **Run chunk comparison, retrieval evaluation, and answer evaluation:**
  ```powershell
  python scripts/run_evaluation.py
  ```

---

## 12. Sample Questions & Responses

**Answerable Question:** *"What is the Fall 2026 Add Date and Drop Date?"*
- Expected behavior: Answers `October 9, 2026` (Add Date) and `November 18, 2026` (Drop Date) with citation `MIT_KEY_001`.

**Unsupported Question:** *"What is the annual undergraduate tuition and dorm meal plan cost at MIT?"*
- Expected behavior: Retrieval scores fall below threshold or lack evidence -> system refuses to answer without guessing (`supported: false`, `citations: []`).

**Ambiguous Question:** *"When is the deadline?"*
- Expected behavior: System asks the user to clarify which term or deadline they are asking about (`supported: false`).

---

## 13. Evaluation Results & Screenshots

Run `python scripts/run_evaluation.py` to generate real evaluation reports inside `evaluation/results/`:
- `evaluation/results/chunk_comparison.csv`
- `evaluation/results/retrieval_dev_tuning.csv`
- `evaluation/results/retrieval_test_results.csv`
- `evaluation/results/retrieval_evaluation.json`
- `evaluation/results/answer_evaluation.json`
- `evaluation/results/answer_evaluation_report.md`

### Screenshots
After starting `uvicorn app:app --reload`, open `http://127.0.0.1:8000`, test one answerable query, one unsupported query, and one ambiguous query, and save screenshots to `static/images/` to link here.

---

## 14. Known Limitations & Future Improvements

### Known Limitations
- **Lexical Matching:** TF-IDF matches keywords and bigrams rather than semantic synonyms; heavily paraphrased queries may score lower.
- **Fixed 3-Document Scope:** Questions outside registration, the 2026–2027 academic calendar, and 2026–2027 key dates are intentionally refused.
- **Single-Turn Context:** Each `/chat` request evaluates the current question independently without multi-turn memory rewriting.

### Future Improvements
- Add hybrid retrieval combining TF-IDF with lightweight local sentence embeddings (`sentence-transformers` on CPU) or BM25.
- Add multi-turn coreference resolution for follow-up questions (e.g., *"What about Spring?"*).
- Automate periodic document refresh checks against `registrar.mit.edu`.
