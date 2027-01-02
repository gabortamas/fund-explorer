"""Search by meaning: compare the question's vector with every chunk's vector.

Building (`fundrag embed`): every chunk's search text (header + text) goes through the
embedding model once; the vectors are saved as one matrix, one row per chunk:

    data/processed/index/vectors.npy   410 rows x 384 numbers (about 0.6 MB)
    data/processed/index/vectors.json  which model, which chunks, when

Searching: embed the question (a few milliseconds), multiply the matrix by that vector
(= the cosine with every chunk, since all vectors have length 1), take the largest.

Why no vector database (Qdrant, pgvector, ...)? With a few thousand chunks a plain
matrix in memory is instant and has nothing to install or run. A vector database pays
off with millions of vectors, or when many processes share one index. When the product
is hosted, pgvector inside Postgres is the natural next step.

The saved vectors belong to one exact list of chunks and one model. If either changed
since (`fundrag chunk` was run again, or FUNDRAG_EMBED_MODEL changed), loading refuses
and asks you to run `fundrag embed` again, rather than silently mixing things up.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from fundrag import config
from fundrag.index.base import Filters, Hit
from fundrag.index.chunk import Chunk, load_chunks
from fundrag.index.embed import Embedder


class StaleIndexError(RuntimeError):
    """The saved vectors do not match the current chunks or model."""


class SemanticIndex:
    """Implements the `Retriever` protocol (index/base.py)."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: Embedder):
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        self.chunks = chunks
        self.vectors = vectors
        self.embedder = embedder

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> SemanticIndex:
        vectors = embedder.passages([c.search_text for c in chunks])
        return cls(chunks, vectors, embedder)

    # --- saving and loading ------------------------------------------------------------

    def save(self, index_dir: Path | None = None) -> Path:
        index_dir = index_dir or config.INDEX_DIR
        index_dir.mkdir(parents=True, exist_ok=True)
        np.save(index_dir / "vectors.npy", self.vectors)
        meta = {
            "model": self.embedder.name,
            "dimensions": int(self.vectors.shape[1]),
            "chunker_version": self.chunks[0].chunker_version if self.chunks else None,
            "chunk_ids": [c.chunk_id for c in self.chunks],
            "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        (index_dir / "vectors.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        return index_dir

    @classmethod
    def load(
        cls,
        embedder: Embedder,
        chunks: list[Chunk] | None = None,
        index_dir: Path | None = None,
    ) -> SemanticIndex:
        index_dir = index_dir or config.INDEX_DIR
        meta_path = index_dir / "vectors.json"
        if not meta_path.exists():
            raise StaleIndexError("No vectors yet. Run `fundrag embed` first.")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        chunks = chunks if chunks is not None else load_chunks()
        if meta["chunk_ids"] != [c.chunk_id for c in chunks]:
            raise StaleIndexError("The chunks changed since the vectors were built. "
                                  "Run `fundrag embed` again.")  # fmt: skip
        if meta["model"] != embedder.name:
            raise StaleIndexError(
                f"The vectors were built with {meta['model']}, but the model is now "
                f"{embedder.name}. Run `fundrag embed` again."
            )
        return cls(chunks, np.load(index_dir / "vectors.npy"), embedder)

    def only(self, isins: set[str]) -> SemanticIndex:
        """The same index without the chunks of other funds; nothing is calculated again."""
        keep = [i for i, c in enumerate(self.chunks) if isins & set(c.isins)]
        return SemanticIndex([self.chunks[i] for i in keep], self.vectors[keep], self.embedder)

    # --- searching -----------------------------------------------------------------------

    def search(self, query: str, k: int = 5, filters: Filters | None = None) -> list[Hit]:
        allowed = np.array([not filters or filters.allows(c) for c in self.chunks])
        if not allowed.any():
            return []
        similarity = self.vectors @ self.embedder.query(query)  # cosine with every chunk
        similarity[~allowed] = -np.inf  # filtered-out chunks can never be chosen
        order = np.argsort(-similarity, kind="stable")[: min(k, int(allowed.sum()))]
        return [
            Hit(rank=r, score=round(float(similarity[i]), 4), chunk=self.chunks[i])
            for r, i in enumerate(order, start=1)
        ]
