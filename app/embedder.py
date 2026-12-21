"""Turns text into 384-dimension vectors.

Two engines, same model (all-MiniLM-L6-v2), same vectors:
- SentenceTransformerEmbedder: PyTorch. Used locally and in docker-compose.
- FastEmbedEmbedder: ONNX Runtime. About half the memory, so it fits Render's free plan.
"""
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    dims: int

    def embed(self, text: str) -> np.ndarray:
        """Return a normalized float32 vector."""
        ...


def _normalize(vec) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, dims: int = 384):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device="cpu")
        self.dims = dims

    def embed(self, text: str) -> np.ndarray:
        return _normalize(self.model.encode(text, normalize_embeddings=True))


class FastEmbedEmbedder:
    def __init__(self, model_name: str, dims: int = 384):
        import os

        from fastembed import TextEmbedding

        # FASTEMBED_CACHE_DIR lets the Docker build pre-download the model into the image.
        self.model = TextEmbedding(model_name=model_name, cache_dir=os.getenv("FASTEMBED_CACHE_DIR"))
        self.dims = dims

    def embed(self, text: str) -> np.ndarray:
        return _normalize(next(iter(self.model.embed([text]))))


def build_embedder(kind: str, model_name: str, dims: int) -> Embedder:
    if kind == "sentence-transformers":
        return SentenceTransformerEmbedder(model_name, dims)
    if kind == "fastembed":
        return FastEmbedEmbedder(model_name, dims)
    raise ValueError(f"Unknown EMBEDDER '{kind}'. Use 'sentence-transformers' or 'fastembed'.")
