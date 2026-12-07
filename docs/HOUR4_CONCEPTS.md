# Hour 4 Concepts — Knowledge Graph & Pipeline Integration

This document explains how PaperGraph AI connects PDF extraction, text chunking, embeddings, SQLite persistence, semantic search, and knowledge graph construction.

---

## 1. What a Knowledge Graph Is
A knowledge graph represents entities as **nodes** and their relationships as **edges**. In PaperGraph AI, we build an undirected NetworkX graph (`networkx.Graph`) in `core/graph_builder.py` (`build_knowledge_graph()`) so you can explore how uploaded research papers relate to shared topics and to one another.

---

## 2. Paper Nodes and Keyword Nodes
`build_knowledge_graph()` creates two distinct node types:
- **Paper nodes** (`node_type="paper"`, node ID `paper:<id>`): Store `paper_id`, `title`, `label`, `filename`, and `page_count`.
- **Keyword nodes** (`node_type="keyword"`, node ID `kw:<keyword>`): Store `keyword` and `label`.

---

## 3. `PAPER_HAS_KEYWORD` and `SIMILAR_TO` Relationships
We only create relationships directly supported by the data:
- **`PAPER_HAS_KEYWORD`**: Connects a Paper node to one of its extracted TF-IDF keyword nodes, storing the TF-IDF `score`. If two papers share a keyword, they naturally connect through that shared keyword node.
- **`SIMILAR_TO`**: Connects two distinct Paper nodes when the cosine similarity between their document-level embeddings meets or exceeds `config.SIMILARITY_THRESHOLD` (default `0.55`). Each `SIMILAR_TO` edge stores its exact `similarity` score.
- Because `nx.Graph()` is undirected and we iterate `i < j`, undirected `SIMILAR_TO` edges are never duplicated.
- **Important:** A high `SIMILAR_TO` score only indicates vector similarity between aggregated chunk embeddings—it does not prove citation, causality, or shared methodology.

---

## 4. Collection-Wide TF-IDF Keyword Extraction
`refresh_corpus_keywords()` in `core/graph_builder.py` gathers the chunk text of every paper in SQLite and passes the collection to `preprocessor.extract_tfidf_keywords()`. Using **TF-IDF** (Term Frequency–Inverse Document Frequency) across the whole collection rewards terms that are frequent in one paper but less common everywhere else, then saves the top keywords per paper via `database.insert_keywords()`.

---

## 5. Document-Level Embeddings & Cosine Similarity
Each paper's `doc_embedding` is computed by `compute_document_embedding()` in `core/embedder.py`, which averages the paper's L2-normalized chunk vectors and L2-normalizes the result. Because every stored `doc_embedding` has unit length ($\|\mathbf{v}\|_2 = 1$), `build_knowledge_graph()` computes pairwise cosine similarity in one matrix multiplication (`matrix @ matrix.T`).

---

## 6. Why Different Embedding Models Must Not Be Compared
Different models produce vectors with different dimensions and unrelated coordinate spaces. Both `search_engine.semantic_search()` and `graph_builder.build_knowledge_graph()` filter by `model_name` and validate `vector_dim`, `dtype`, and byte length via `deserialize_vector()` so embeddings from different models are never compared.

---

## 7. The PDF Ingestion Pipeline
`ingest_pdf_bytes()` in `core/pipeline.py` orchestrates ingestion:
1. Initialize SQLite (`database.init_db()`).
2. Extract page-by-page text, metadata, and SHA-256 hash (`pdf_extractor.extract_pdf()`).
3. Check for duplicates (`database.get_paper_by_hash()`).
4. Reject scanned/empty-text PDFs early (`extraction.is_scanned` or empty `chunk_pages()`) with `status="scanned_warning"` before writing any file or database row.
5. Encode chunks (`Embedder.encode_texts()`) and compute `doc_embedding` in memory.
6. Write the raw PDF to `data/uploads/` and execute all SQLite writes in a single transaction.

---

## 8. SHA-256 Duplicate Detection
`extract_pdf()` computes a SHA-256 hash of the raw PDF bytes (`file_hash`), which is stored in a `UNIQUE` column in `papers`. Re-uploading the exact same PDF immediately returns `status="duplicate"` without creating duplicate papers, chunks, or upload files.

---

## 9. Why Ingestion Needs Transaction Safety
If paper insertion committed before chunking or embedding finished, a crash mid-way would leave an orphaned paper with zero chunks—and future retries would be blocked by `file_hash` duplicate detection. `ingest_pdf_bytes()` computes embeddings first, then wraps `database.insert_paper()`, `database.insert_chunks()`, `database.update_paper_embedding()`, and `graph_builder.refresh_corpus_keywords()` in a single `with database.get_connection(db_path) as conn:` transaction. If any step fails, SQLite rolls back automatically and the saved upload file is deleted so the upload can be safely retried.

---

## 10. How Semantic Search & the Knowledge Graph Connect
Both `pipeline.search_papers()` and `pipeline.get_knowledge_graph()` read from the same SQLite database populated by `ingest_pdf_bytes()`:
- **Semantic search** (`search_engine.semantic_search()`) queries `chunks` to return ranked passages with `start_page` and `end_page`.
- **Knowledge graph** (`graph_builder.build_knowledge_graph()`) reads `papers` and `keywords` to visualize topic overlap (`PAPER_HAS_KEYWORD`) and document similarity (`SIMILAR_TO`).
