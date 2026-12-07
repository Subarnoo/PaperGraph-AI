"""Centralised configuration, paths, and pipeline defaults for PaperGraph AI."""

from pathlib import Path

# Project root and data directories
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
UPLOADS_DIR: Path = DATA_DIR / "uploads"
PROCESSED_DIR: Path = DATA_DIR / "processed"
DB_PATH: Path = DATA_DIR / "papergraph.db"

# Embedding settings
EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM: int = 384
EMBEDDING_DTYPE: str = "float32"
EMBEDDING_MAX_SEQ_LENGTH: int = 256

# Text chunking & NLP settings
# 160 words (~210-240 WordPiece tokens) keeps chunks within all-MiniLM-L6-v2's 256-token limit
CHUNK_SIZE_WORDS: int = 160
CHUNK_OVERLAP_WORDS: int = 30
TOP_K_KEYWORDS: int = 8

# Search & Knowledge Graph defaults
DEFAULT_SEARCH_TOP_K: int = 5
SIMILARITY_THRESHOLD: float = 0.55


def ensure_directories() -> None:
    """Create required local data directories if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
