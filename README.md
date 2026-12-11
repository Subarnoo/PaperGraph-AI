# PaperGraph AI

**Local-First Research Paper Intelligence & Knowledge Graph Platform**

PaperGraph AI ingests academic PDFs locally, extracts page-tracked text chunks, generates 384-dimensional semantic embeddings with `sentence-transformers/all-MiniLM-L6-v2`, persists vectors and metadata in SQLite, and provides semantic passage search alongside an interactive NetworkX/PyVis knowledge graph inside a dark-graphite Streamlit workspace.

---

## Problem Statement

Students and researchers often manage growing collections of PDF papers without a private, local way to:
1. Search across all documents by **meaning** rather than exact keyword overlap, while keeping exact page-range citations.
2. Visualize how papers relate through **shared technical keywords** and **document-level semantic similarity** without uploading papers to third-party cloud APIs.

---

## Key Features

- **Multi-PDF Ingestion & Deduplication:** Extracts text page-by-page with PyMuPDF (`pymupdf`), preserves available PDF metadata, and detects duplicate uploads via SHA-256 hashing.
- **Page-Tracked Chunking:** Splits cleaned text into 160-word overlapping chunks (30-word overlap) sized for `all-MiniLM-L6-v2`'s 256-token window, preserving exact `start_page` and `end_page` spans.
- **Transactional Persistence:** Stores papers, chunks, normalized `float32` embeddings (with `model_name`, `vector_dim`, and `dtype` metadata), and TF-IDF keywords in SQLite inside a single atomic transaction per upload.
- **Semantic Passage Search:** Ranks matching passages by cosine similarity, suppresses near-duplicate chunks from the same paper, and links each result to its source paper and page range.
- **Interactive Knowledge Graph:** Builds an undirected NetworkX graph with `Paper` and `Keyword` nodes (`PAPER_HAS_KEYWORD` and `SIMILAR_TO` edges) rendered interactively in dark graphite via PyVis.
- **Research Paper Library:** Lists indexed papers with metadata, chunk/keyword counts, and two-step confirmed deletion.

---

## Architecture

```mermaid
flowchart TD
    UI["Streamlit Workspace (app.py, ui/, assets/)"] --> Pipeline["Orchestration Facade (core/pipeline.py)"]
    Pipeline --> Extractor["PDF Extractor (core/pdf_extractor.py)"]
    Pipeline --> Preprocessor["Text Preprocessor & TF-IDF (core/preprocessor.py)"]
    Pipeline --> Embedder["Embedding Engine (core/embedder.py)"]
    Pipeline --> Search["Semantic Search (core/search_engine.py)"]
    Pipeline --> Graph["Knowledge Graph Builder (core/graph_builder.py)"]
    Extractor --> DB["SQLite Persistence (core/database.py → data/papergraph.db)"]
    Preprocessor --> DB
    Embedder --> DB
    DB --> Search
    DB --> Graph
```

---

## Technology Stack

- **Language:** Python 3.14
- **Frontend:** Streamlit, HTML, CSS, JavaScript
- **PDF Extraction:** PyMuPDF (`pymupdf`)
- **Embeddings & ML:** `sentence-transformers` (`all-MiniLM-L6-v2`), PyTorch (CPU), Scikit-learn (TF-IDF), NumPy
- **Graph & Visualization:** NetworkX, PyVis, Plotly, Pandas
- **Database:** SQLite (`sqlite3`)
- **Testing:** Pytest

---

## How the Core Pipelines Work

### 1. PDF Ingestion Pipeline (`core/pipeline.py`)
1. `extract_pdf()` reads PDF bytes, extracts 1-based page text and available metadata, and computes a SHA-256 `file_hash`.
2. `get_paper_by_hash()` blocks duplicate uploads (`status="duplicate"`).
3. Scanned/image-only or empty-text PDFs are flagged early (`status="scanned_warning"`) before writing to disk or SQLite.
4. `chunk_pages()` cleans hyphenation/control characters and creates 160-word overlapping chunks with `start_page` and `end_page`.
5. `Embedder.encode_texts()` generates L2-normalized `float32` 384-dim vectors; `compute_document_embedding()` averages and re-normalizes chunk vectors into `doc_embedding`.
6. The raw PDF is saved to `data/uploads/`, and paper, chunks, embeddings, and corpus-wide TF-IDF keywords are committed in a single SQLite transaction (rolling back and cleaning up the file on failure).

### 2. Semantic Search (`core/search_engine.py`)
1. Encodes the user's query with the same `all-MiniLM-L6-v2` model.
2. Loads only stored chunks matching `model_name`, validating `vector_dim`, `dtype`, byte length, and finiteness.
3. Computes cosine similarity via matrix dot product (`matrix @ query_vec`), suppresses near-duplicate chunks per paper (`>= 0.92`), and returns top-$K$ results with `p. X` / `pp. X–Y` citations.

### 3. Knowledge Graph Construction (`core/graph_builder.py`)
1. Adds `Paper` nodes (amber) and `Keyword` nodes (teal) from collection-wide TF-IDF extraction (`_ACADEMIC_STOP_WORDS` filters boilerplate such as `et`, `al`, `arxiv`, `fig`, `table`).
2. Connects papers to keywords with `PAPER_HAS_KEYWORD` edges.
3. Computes pairwise cosine similarity across compatible `doc_embedding` vectors and adds undirected `SIMILAR_TO` edges where similarity meets the configurable threshold.

---

## Installation (Windows)

```powershell
# 1. Clone the repository and enter the directory
cd PaperGraph-AI

# 2. Create and activate an isolated Python virtual environment
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install pinned dependencies (uses CPU-only PyTorch via requirements.txt)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## Running the Application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Running the automated test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Project Structure

```text
PaperGraph-AI/
├── app.py                      # Streamlit entry point & page routing
├── requirements.txt            # Pinned dependencies (CPU PyTorch index included)
├── README.md                   # Project documentation
├── .gitignore                  # Excludes .venv, *.db, data/uploads, secrets
├── assets/
│   ├── styles.css              # Dark graphite design system (amber/teal accents)
│   └── spider_web_loader.html  # Initial model-loading canvas animation
├── core/
│   ├── config.py               # Centralised paths, model, and chunking settings
│   ├── database.py             # SQLite schema, connection context, CRUD
│   ├── pdf_extractor.py        # PyMuPDF extraction & SHA-256 hashing
│   ├── preprocessor.py         # Text cleaning, page-tracked chunking, TF-IDF
│   ├── embedder.py             # SentenceTransformer wrapper & BLOB serialization
│   ├── search_engine.py        # Cosine similarity search & deduplication
│   ├── graph_builder.py        # NetworkX Paper/Keyword graph builder
│   └── pipeline.py             # Atomic ingestion & UI backend facade
├── ui/
│   ├── theme.py                # CSS injection, headers, empty states
│   ├── splash.py               # @st.cache_resource model loader + splash gate
│   ├── sidebar.py              # Custom navigation & collection status
│   └── views/                  # overview_view, upload_view, search_view, graph_view, library_view
├── docs/
│   └── HOUR4_CONCEPTS.md       # Technical notes on graph & pipeline design
└── tests/                      # Pytest unit & integration suite (28 tests)
```

---

## Current Limitations

- **No OCR:** Scanned or image-only PDFs are detected and warned (`scanned_warning`) rather than processed with OCR.
- **No LLM-Based Answers:** Semantic search retrieves and ranks matching source passages from your PDFs; it does not generate synthesized LLM answers.
- **Mean-Pooled Document Embeddings:** Each paper's `doc_embedding` is the L2-normalized mean of its chunk embeddings, not a single-pass full-document transformer encoding.
- **Similarity Is Not Scientific Proof:** A `SIMILAR_TO` edge indicates vector similarity in embedding space; it does not prove citation, causality, or verified scientific relationships.
- **Local Single-User Scope:** Uses local SQLite storage designed for single-user desktop evaluation.

---

## Screenshots

*Run `.\.venv\Scripts\python.exe -m streamlit run app.py` and capture screenshots of Overview, Upload, Search, Knowledge Graph, and Library in `assets/screenshots/`.*
