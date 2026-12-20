"""Lazy-loaded local multilingual text embedder for 384-dim `pgvector` semantic search.

Does not import `torch` or `sentence_transformers` until `.encode()` is actually invoked,
so importing `furniture_db` or running non-embedding tests never downloads model weights.
"""

from __future__ import annotations

import hashlib
import math
from typing import List, Protocol, Sequence

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIM = 384


class EmbeddingProvider(Protocol):
    """Protocol implemented by semantic embedding backends."""

    dim: int

    def encode(self, texts: Sequence[str], batch_size: int = 64) -> List[List[float]]: ...


class SentenceTransformerEmbedder:
    """Local `sentence-transformers` embedder returning L2-normalized float vectors."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: str | None = None,
        dim: int = EMBEDDING_DIM,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.dim = dim
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "Semantic embeddings require 'sentence-transformers'. "
                    "Install with: pip install 'sentence-transformers>=3.0.0'"
                ) from exc
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def encode(self, texts: Sequence[str], batch_size: int = 64) -> List[List[float]]:
        if not texts:
            return []
        model = self._load()
        vecs = model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return [[float(x) for x in row] for row in vecs]


class DeterministicHashEmbedder:
    """Zero-dependency deterministic bag-of-tokens hash embedder for offline unit tests."""

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim

    def encode(self, texts: Sequence[str], batch_size: int = 64) -> List[List[float]]:
        out: List[List[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            tokens = [tok for tok in text.lower().split() if tok]
            for tok in tokens:
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 1e-12:
                vec = [v / norm for v in vec]
            out.append(vec)
        return out
