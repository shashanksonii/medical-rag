"""General medical knowledge retrieval (Milestone 6).

curated markdown -> section-aware chunks -> embeddings -> FAISS (or NumPy) index.

The built index is saved under ``data/indexes/knowledge/`` together with a manifest
(embedder name, chunking settings and a hash of the corpus). It is rebuilt
automatically when any of these change, so a stale index is never used.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from app.core.config import Settings
from app.retrieval.chunking import load_corpus
from app.retrieval.embeddings import Embedder, get_embedder
from app.retrieval.schemas import Evidence, KnowledgeChunk
from app.retrieval.vector_index import NumpyIndex, VectorIndex, make_index

logger = logging.getLogger(__name__)


def corpus_fingerprint(directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(directory).glob("*.md")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


class KnowledgeRetriever:
    def __init__(
        self,
        chunks: list[KnowledgeChunk],
        embedder: Embedder,
        index: VectorIndex,
        *,
        min_score: float = 0.25,
    ) -> None:
        if len(index) != len(chunks):
            raise ValueError("index and chunk list have different sizes")
        self.chunks = chunks
        self.embedder = embedder
        self.index = index
        self.min_score = min_score

    @classmethod
    def build(
        cls,
        chunks: list[KnowledgeChunk],
        embedder: Embedder,
        backend: str = "numpy",
        *,
        min_score: float = 0.25,
    ) -> KnowledgeRetriever:
        vectors = embedder.embed([c.text for c in chunks])
        index = make_index(backend, vectors.shape[1])
        index.add(vectors)
        return cls(chunks, embedder, index, min_score=min_score)

    @classmethod
    def from_settings(
        cls, settings: Settings, *, index_dir: Path | None = None, rebuild: bool = False
    ) -> KnowledgeRetriever:
        embedder = get_embedder(settings)
        index_dir = index_dir or settings.data_dir / "indexes" / "knowledge"
        manifest = {
            "embedder": embedder.name,
            "backend": settings.vector_index_backend,
            "chunk_size": settings.chunk_size_words,
            "chunk_overlap": settings.chunk_overlap_words,
            "corpus": corpus_fingerprint(settings.knowledge_dir),
        }
        index_file = index_dir / ("index.faiss" if manifest["backend"] == "faiss" else "index.npy")
        manifest_file = index_dir / "manifest.json"
        chunks_file = index_dir / "chunks.json"

        if not rebuild and manifest_file.exists() and index_file.exists() and chunks_file.exists():
            if json.loads(manifest_file.read_text(encoding="utf-8")) == manifest:
                chunks = [KnowledgeChunk(**c) for c in json.loads(chunks_file.read_text("utf-8"))]
                if manifest["backend"] == "faiss":
                    from app.retrieval.vector_index import FaissIndex

                    index: VectorIndex = FaissIndex.load(index_file)
                else:
                    index = NumpyIndex.load(index_file)
                logger.info("Loaded knowledge index (%d chunks)", len(chunks))
                return cls(chunks, embedder, index, min_score=settings.knowledge_min_score)

        chunks = load_corpus(
            settings.knowledge_dir,
            size=settings.chunk_size_words,
            overlap=settings.chunk_overlap_words,
        )
        retriever = cls.build(
            chunks, embedder, settings.vector_index_backend, min_score=settings.knowledge_min_score
        )
        index_dir.mkdir(parents=True, exist_ok=True)
        retriever.index.save(index_file)
        chunks_file.write_text(
            json.dumps([c.model_dump() for c in chunks], ensure_ascii=False, indent=1), "utf-8"
        )
        manifest_file.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        logger.info("Built knowledge index (%d chunks) with %s", len(chunks), embedder.name)
        return retriever

    def search(self, query: str, k: int = 4, *, min_score: float | None = None) -> list[Evidence]:
        threshold = self.min_score if min_score is None else min_score
        scores, ids = self.index.search(self.embedder.embed([query]), k)
        hits = []
        for score, idx in zip(scores[0], ids[0], strict=True):
            if idx < 0 or float(score) < threshold:
                continue
            chunk = self.chunks[int(idx)]
            hits.append(
                Evidence(
                    kind="K",
                    evidence_id=chunk.chunk_id,
                    text=chunk.text,
                    score=round(float(score), 4),
                    source_file=chunk.source_file,
                    section=chunk.section,
                )
            )
        return hits
