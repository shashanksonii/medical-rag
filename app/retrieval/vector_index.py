"""Vector indexes for inner-product (cosine) search.

``FaissIndex`` (faiss.IndexFlatIP, exact search) is used in normal operation;
``NumpyIndex`` gives the same results without FAISS and is used by tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np


class VectorIndex(Protocol):
    name: str

    def add(self, vectors: np.ndarray) -> None: ...

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]: ...

    def __len__(self) -> int: ...

    def save(self, path: Path) -> None: ...


class NumpyIndex:
    name = "numpy"

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._vectors = np.zeros((0, dim), dtype=np.float32)

    def add(self, vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"expected vectors of dimension {self.dim}")
        self._vectors = np.vstack([self._vectors, vectors])

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        query = np.atleast_2d(np.asarray(query, dtype=np.float32))
        k = min(k, len(self))
        if k == 0:
            return np.zeros((len(query), 0), np.float32), np.zeros((len(query), 0), np.int64)
        scores = query @ self._vectors.T
        # Stable sort keeps ties in insertion order, like FAISS flat indexes.
        order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        return np.take_along_axis(scores, order, axis=1), order.astype(np.int64)

    def __len__(self) -> int:
        return len(self._vectors)

    def save(self, path: Path) -> None:
        np.save(Path(path), self._vectors)

    @classmethod
    def load(cls, path: Path) -> NumpyIndex:
        vectors = np.load(Path(path))
        index = cls(vectors.shape[1])
        index.add(vectors)
        return index


class FaissIndex:  # pragma: no cover - exercised where faiss-cpu is installed
    name = "faiss"

    def __init__(self, dim: int, index=None) -> None:
        import faiss

        self.dim = dim
        self._index = index if index is not None else faiss.IndexFlatIP(dim)

    def add(self, vectors: np.ndarray) -> None:
        self._index.add(np.ascontiguousarray(vectors, dtype=np.float32))

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        query = np.ascontiguousarray(np.atleast_2d(query), dtype=np.float32)
        k = min(k, len(self))
        if k == 0:
            return np.zeros((len(query), 0), np.float32), np.zeros((len(query), 0), np.int64)
        return self._index.search(query, k)

    def __len__(self) -> int:
        return int(self._index.ntotal)

    def save(self, path: Path) -> None:
        import faiss

        faiss.write_index(self._index, str(path))

    @classmethod
    def load(cls, path: Path) -> FaissIndex:
        import faiss

        index = faiss.read_index(str(path))
        return cls(index.d, index)


def make_index(backend: str, dim: int) -> VectorIndex:
    if backend == "faiss":
        try:
            return FaissIndex(dim)
        except ImportError as exc:
            raise RuntimeError(
                "faiss-cpu is not installed. Run `pip install -r requirements.txt` "
                "or set MEDRAG_VECTOR_INDEX_BACKEND=numpy."
            ) from exc
    if backend == "numpy":
        return NumpyIndex(dim)
    raise ValueError(f"Unknown vector index backend: {backend}")
