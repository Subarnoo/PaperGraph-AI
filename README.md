# PaperGraph AI

**Local Research Paper Intelligence & Knowledge Graph Platform**

PaperGraph AI is a local-first Python application that ingests academic PDFs, extracts page-tracked text chunks, generates normalized dense embeddings with `sentence-transformers/all-MiniLM-L6-v2`, indexes them in SQLite, and surfaces semantic passage search alongside an interactive NetworkX/PyVis knowledge graph inside a dark-graphite Streamlit workspace.

---

## Problem Statement

Researchers and students frequently accumulate dozens of PDF papers without an easy way to:
1. Search across all papers by **meaning** rather than exact keyword matches, with exact page-range citations.
2. See how papers connect through **shared technical keywords** and **document-level semantic similarity**—without sending private PDFs to external cloud APIs.

---

## Features

- **Atomic PDF Ingestion (`core/pipeline.py`):**
  - Page-by-page extraction via PyMuPDF (`pymupdf`) preserving 1-based page numbers and available metadata.
  - SHA-256 duplicate detection so re-uploading an identical PDF never creates duplicate records.
  - Early detection of scanned/image-only or empty-text PDFs before writing to disk or SQLite.
  - Single-transaction SQLite persistence with automatic rollback and file cleanup on failure.
- **Page-Tracked Chunking (`core/preprocessor.py`):**
  - Cleans control characters and line-break hyphenation while preserving scientific notation and equations.
  - Splits text into 160-word overlapping chunks (30-word overlap) that fit within `all-MiniLM-L6-v2`'s 256-token sequence limit, tracking exact `start_page` and `end_page`.
- **Semantic Passage Search (`core/search_engine.py`):**
  - Encodes natural-language queries with the same `all-MiniLM-L6-v2` model, filters strictly by `model_name`, computes cosine similarity on L2-normalized `float32` vectors, and suppresses near-duplicate chunks from the same paper.
- **Knowledge Graph (`core/graph_builder.py` & `ui/views/graph_view.py`):**
  - Builds an undirected NetworkX graph with `Paper` and `Keyword` nodes.
  - Creates `PAPER_HAS_KEYWORD` edges from collection-wide TF-IDF extraction and `SIMILAR_TO` edges from document-level cosine similarity above a configurable threshold.
  - Renders interactively in dark graphite via PyVis.
- **Five-Page Streamlit Workspace (`app.py` & `ui/`):**
  - `Overview`, `Upload`, `Search`, `Knowledge Graph`, and `Library` (with two-step confirmed deletion).

---

## Architecture

```text
Streamlit UI (app.py, ui/, assets/)
        │
        ▼
Orchestration Facade (core/pipeline.py)
        │
        ├──► core/pdf_extractor.py   (PyMuPDF text, metadata, SHA-256)
        ├──► core/preprocessor.py    (cleaning, page-tracked chunks, TF-IDF)
        ├──► core/embedder.py        (all-MiniLM-L6-v2, L2-norm float32, BLOBs)
        ├──► core/search_engine.py   (model-checked cosine similarity search)
        └──► core/graph_builder.py   (NetworkX Paper/Keyword graph)
        │
        ▼
SQLite Persistence (core/database.py → data/papergraph.db) + data/uploads/
```

---

## Technology Stack

- **Language:** Python 3.14.7
- **PDF Processing:** PyMuPDF (`pymupdf`)
- **Embeddings & NLP:** `sentence-transformers` (`all-MiniLM-L6-v2`), PyTorch (CPU), Scikit-learn (TF-IDF), NumPy
- **Graph & Visualization:** NetworkX, PyVis, Plotly, Pandas
- **Persistence:** SQLite (`sqlite3`)
- **Frontend:** Streamlit
- **Testing:** `pytest`

---

## Installation (Windows)

```powershell
# 1. Clone the repository and enter the folder
cd C:\Users\subar\Documents\PaperGraph-AI

# 2. Create and activate an isolated virtual environment
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install pinned dependencies (uses CPU-only PyTorch via --extra-index-url in requirements.txt)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## Running the Application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On first launch, `sentence-transformers/all-MiniLM-L6-v2` is loaded on CPU (downloaded from Hugging Face if not already cached locally) while the spider-web initialization loader is displayed.

Running the automated test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## How the Core Pipelines Work

1. **Ingestion Pipeline:** `ingest_pdf_bytes()` extracts text and SHA-256 hash → checks for duplicates → rejects scanned/empty-text PDFs early → chunks pages with `start_page`/`end_page` → encodes 384-dim L2-normalized `float32` chunk vectors and an aggregate `doc_embedding` (mean of chunk vectors, re-normalized) → writes the PDF to `data/uploads/` and commits paper, chunks, embeddings, and refreshed TF-IDF keywords in a single SQLite transaction.
2. **Semantic Search:** `semantic_search()` encodes the query with the same model, loads only chunks matching `model_name`, validates vector dimensions/bytes/finiteness, computes cosine similarity (`matrix @ query_vec`), and returns ranked passages with exact `p. X` / `pp. X–Y` citations.
3. **Knowledge Graph:** `build_knowledge_graph()` creates `Paper` nodes (amber) and `Keyword` nodes (teal), linking them with `PAPER_HAS_KEYWORD` edges (TF-IDF score) and undirected `SIMILAR_TO` edges (document cosine similarity `>= threshold`).

---

## Current Limitations

- **No OCR:** Scanned or image-only PDFs are detected and flagged with a warning (`scanned_warning`) rather than processed with OCR.
- **Document Embedding Approximation:** Each paper's `doc_embedding` is the L2-normalized mean of its chunk embeddings, not a single-pass full-document transformer encoding.
- **Similarity ≠ Proof:** A `SIMILAR_TO` edge reflects vector similarity in embedding space; it does not prove citation, causality, or verified scientific methodology links.
- **Clustering Not Yet Exposed:** K-means topic clustering and 2D projection are not part of the current MVP interface.
- **Local Single-User Scope:** Designed for local desktop use with SQLite, not multi-user concurrent production deployment.

---

## Screenshots

*Add screenshots of the Overview, Upload, Semantic Search, Knowledge Graph, and Library pages in `assets/screenshots/` after running `streamlit run app.py` locally.*
