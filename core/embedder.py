"""Embedding generation, validation, and binary serialization for PaperGraph AI."""

from functools import lru_cache
from typing import Any, Protocol, Sequence

import numpy as np

from core import config


class EmbeddingModelProtocol(Protocol):
    """Minimal protocol satisfied by SentenceTransformer and unit-test mocks."""

    max_seq_length: int

    def encode(
        self,
        sentences: list[str],
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        ...

    def get_embedding_dimension(self) -> int:
        ...

    def get_sentence_embedding_dimension(self) -> int:
        ...


@lru_cache(maxsize=2)
def load_embedding_model(
    model_name: str = config.EMBEDDING_MODEL_NAME,
    device: str = "cpu",
) -> Any:
    """Load and cache a SentenceTransformer model, preferring local HF cache first."""
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(model_name, device=device, local_files_only=True)
    except OSError:
        # Model is not yet in the local Hugging Face cache; download once.
        return SentenceTransformer(model_name, device=device)


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D or 2D float32 array safely (zero vectors stay zero)."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return (arr / norm).astype(np.float32) if norm > 0.0 else arr.copy()
    if arr.ndim == 2:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        out = np.zeros_like(arr, dtype=np.float32)
        np.divide(arr, norms, out=out, where=norms > 0.0)
        return out
    raise ValueError(f"Expected 1D or 2D array for normalization, got {arr.ndim}D.")


def serialize_vector(
    vector: np.ndarray,
    expected_dim: int = config.EMBEDDING_DIM,
) -> bytes:
    """Validate and convert a 1D float32 embedding vector into raw bytes."""
    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim != 1 or arr.shape[0] != expected_dim:
        raise ValueError(
            f"Expected 1D vector of length {expected_dim}, got shape {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Cannot serialize vector containing NaN or Inf values.")
    return arr.tobytes()


def deserialize_vector(
    blob: bytes,
    expected_dim: int = config.EMBEDDING_DIM,
    expected_dtype: str = config.EMBEDDING_DTYPE,
    expected_model: str | None = None,
    actual_model: str | None = None,
    actual_dtype: str | None = None,
) -> np.ndarray:
    """Deserialize and validate a stored embedding BLOB into a 1D float32 NumPy array."""
    if expected_model is not None and actual_model != expected_model:
        raise ValueError(
            f"Model mismatch: expected '{expected_model}', got '{actual_model}'."
        )
    if actual_dtype is not None and actual_dtype != expected_dtype:
        raise ValueError(
            f"Dtype mismatch: expected '{expected_dtype}', got '{actual_dtype}'."
        )
    if expected_dtype != "float32":
        raise ValueError(f"Unsupported embedding dtype: '{expected_dtype}'.")
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise ValueError("Embedding BLOB must be bytes-like.")

    expected_bytes = expected_dim * np.dtype(np.float32).itemsize
    if len(blob) != expected_bytes:
        raise ValueError(
            f"Byte length mismatch: expected {expected_bytes} bytes for dim={expected_dim}, "
            f"got {len(blob)} bytes."
        )

    vec = np.frombuffer(blob, dtype=np.float32).copy()
    if vec.shape != (expected_dim,):
        raise ValueError(f"Invalid deserialized shape: {vec.shape}.")
    if not np.all(np.isfinite(vec)):
        raise ValueError("Deserialized vector contains NaN or Inf values.")
    return vec


def compute_document_embedding(
    chunk_vectors: np.ndarray,
    expected_dim: int = config.EMBEDDING_DIM,
) -> np.ndarray | None:
    """Compute a document-level embedding by averaging chunk vectors and L2-normalizing.

    Note: This is an aggregate of chunk embeddings, not an embedding produced by
    passing the entire paper through the transformer in a single pass.
    """
    arr = np.asarray(chunk_vectors, dtype=np.float32)
    if arr.size == 0:
        return None
    if arr.ndim != 2 or arr.shape[1] != expected_dim:
        raise ValueError(
            f"Expected 2D array of shape (N, {expected_dim}), got {arr.shape}."
        )
    mean_vec = np.mean(arr, axis=0, dtype=np.float32)
    return l2_normalize(mean_vec)


class Embedder:
    """Generates validated, L2-normalized float32 embeddings for chunks and queries."""

    def __init__(
        self,
        model_name: str = config.EMBEDDING_MODEL_NAME,
        device: str = "cpu",
        model: EmbeddingModelProtocol | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._model = model if model is not None else load_embedding_model(model_name, device)
        if hasattr(self._model, "get_embedding_dimension"):
            self.vector_dim = int(self._model.get_embedding_dimension())
        else:
            self.vector_dim = int(self._model.get_sentence_embedding_dimension())
        self.dtype = config.EMBEDDING_DTYPE
        self.max_seq_length = int(getattr(self._model, "max_seq_length", config.EMBEDDING_MAX_SEQ_LENGTH))

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a batch of texts into an (N, vector_dim) L2-normalized float32 array.

        Empty or whitespace-only batches return an empty array of shape (0, vector_dim).
        """
        if not texts:
            return np.empty((0, self.vector_dim), dtype=np.float32)

        cleaned = [t.strip() for t in texts]
        if not any(cleaned):
            return np.empty((0, self.vector_dim), dtype=np.float32)

        raw = self._model.encode(
            cleaned,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        if arr.ndim != 2 or arr.shape != (len(cleaned), self.vector_dim):
            raise ValueError(
                f"Unexpected embedding shape {arr.shape}; expected ({len(cleaned)}, {self.vector_dim})."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Model produced NaN or Inf values in embeddings.")
        return l2_normalize(arr)

    def encode_text(self, text: str) -> np.ndarray | None:
        """Encode a single non-empty string into a 1D L2-normalized float32 vector."""
        if not text or not text.strip():
            return None
        return self.encode_texts([text])[0]
