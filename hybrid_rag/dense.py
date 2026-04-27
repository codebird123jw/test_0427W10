from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import numpy as np

from .types import Document, RetrievalResult


class DenseEncoder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray:
        ...


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class LocalHashEncoder:
    """Dependency-light dense encoder fallback.

    It approximates dense semantic retrieval with deterministic hashed token
    vectors, so the pipeline can run even without model downloads.
    """

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim

    def _token_to_index_sign(self, token: str) -> tuple[int, float]:
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()
        idx = int(digest[:8], 16) % self.dim
        sign = 1.0 if int(digest[8:10], 16) % 2 == 0 else -1.0
        return idx, sign

    def encode(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = _tokenize(text)
            if not tokens:
                continue
            for token in tokens:
                idx, sign = self._token_to_index_sign(token)
                matrix[i, idx] += sign * (1.0 + math.log(1 + len(token)))
        return _l2_normalize(matrix)


class SentenceTransformerEncoder:
    """Modern dense encoder wrapper.

    Reference:
    - Chen et al. (2024). BGE M3-Embedding: Multi-Lingual, Multi-Functionality,
      Multi-Granularity Text Embeddings.
    """

    _MODEL_CACHE: dict[tuple[str, str | None], object] = {}

    def __init__(self, model_name: str = "BAAI/bge-m3", device: str | None = None) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. "
                "Install dependencies or use LocalHashEncoder."
            ) from exc

        if device and device.startswith("cuda"):
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError("torch is required for CUDA device.") from exc
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False.")

        self.model_name = model_name
        self.device = device
        cache_key = (model_name, device)
        if cache_key in self._MODEL_CACHE:
            self.model = self._MODEL_CACHE[cache_key]
        else:
            if device:
                self.model = SentenceTransformer(model_name, device=device)
            else:
                self.model = SentenceTransformer(model_name)
            self._MODEL_CACHE[cache_key] = self.model

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)


class DenseRetriever:
    def __init__(self, encoder: DenseEncoder) -> None:
        self.encoder = encoder
        self.documents: list[Document] = []
        self._embeddings: np.ndarray | None = None

    def fit(self, documents: list[Document]) -> None:
        self.documents = documents
        texts = [doc.text for doc in documents]
        self._embeddings = self.encoder.encode(texts)
        if self._embeddings.ndim != 2:
            raise ValueError("Dense embeddings must be a 2D matrix.")

    def search(self, query: str, top_k: int = 10) -> list[RetrievalResult]:
        if self._embeddings is None or not self.documents:
            return []

        query_vec = self.encoder.encode([query])[0]
        doc_scores = np.dot(self._embeddings, query_vec)
        top_indices = np.argsort(doc_scores)[::-1][:top_k]

        results: list[RetrievalResult] = []
        for rank, idx in enumerate(top_indices.tolist(), start=1):
            doc = self.documents[idx]
            score = float(doc_scores[idx])
            results.append(
                RetrievalResult(
                    doc_id=doc.doc_id,
                    text=doc.text,
                    score=score,
                    rank=rank,
                    source="dense",
                    metadata=doc.metadata.copy(),
                )
            )
        return results
