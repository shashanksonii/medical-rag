"""Text embedders.

* ``SentenceTransformerEmbedder`` - the real one (multilingual MiniLM by default), so
  English, Hindi and Hinglish text share one vector space.
* ``HashingEmbedder`` - an offline stand-in (character n-gram hashing, scikit-learn).
  No model download, deterministic; used by tests and when no model is available.
  It only matches by spelling, so Hindi queries rely on query expansion (see query.py).

All embedders return L2-normalised float32 vectors, so a dot product is the cosine.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from app.core.config import Settings


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _normalise(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class HashingEmbedder:
    def __init__(self, n_features: int = 2**14) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer

        self.name = f"hashing-char-3-5-{n_features}"
        self._vectorizer = HashingVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            n_features=n_features,
            alternate_sign=False,
            norm=None,
            lowercase=True,
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._vectorizer.n_features), dtype=np.float32)
        matrix = self._vectorizer.transform(texts)
        matrix.data = np.log1p(matrix.data)  # damp very frequent n-grams
        return _normalise(matrix.toarray())


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError(
                "sentence-transformers is not installed. Run `pip install -r requirements.txt` "
                "or set MEDRAG_EMBEDDING_BACKEND=hashing."
            ) from exc
        self.name = model_name
        self._model = SentenceTransformer(model_name, device="cpu")

    def embed(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - needs the model
        if not texts:
            dim = self._model.get_sentence_embedding_dimension()
            return np.zeros((0, dim), dtype=np.float32)
        vectors = self._model.encode(
            texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
        )
        return _normalise(vectors)


_CACHE: dict[tuple[str, str], Embedder] = {}


def get_embedder(settings: Settings) -> Embedder:
    """Return a cached embedder (loading a model is slow)."""
    key = (settings.embedding_backend, settings.embedding_model)
    if key not in _CACHE:
        if settings.embedding_backend == "hashing":
            _CACHE[key] = HashingEmbedder()
        else:
            _CACHE[key] = SentenceTransformerEmbedder(settings.embedding_model)
    return _CACHE[key]
