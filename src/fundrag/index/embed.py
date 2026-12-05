"""Turn text into vectors with a small model that runs on your own laptop.

What is an embedding?
A neural network reads a text and outputs a fixed-length list of numbers (here 384),
a point in a 384-dimensional space. The network was trained so that texts with similar
meaning land close together: "Can I lose all my money?" ends up near "You could lose
some or all of your investment", although the two share almost no words. That is what
keyword search (BM25) cannot do.

How close is close? We use cosine similarity: the cosine of the angle between two
vectors, from -1 (opposite) through 0 (unrelated) to 1 (same direction). If every vector
is first scaled to length 1 ("normalised"), the cosine is just the dot product, so
comparing a question with all chunks is a single matrix-vector multiplication.

The model: BAAI/bge-small-en-v1.5 by default (Beijing Academy of Artificial
Intelligence, 2023): 33 million parameters, a 67 MB download, English, reads up to 512
tokens (word pieces; roughly 2,000 characters) and ignores the rest. Small and old by
today's standards, but fast on a laptop CPU. Change it with FUNDRAG_EMBED_MODEL.
`fundrag embed` reports how many chunks reach the 512-token limit: the model does not
see their ends (keyword search still does).

The library: fastembed (by Qdrant) runs the model with ONNX Runtime, a lean engine for
running trained networks, instead of PyTorch, which is a much larger install. On first
use it downloads the model from Hugging Face into data/models/ (kept out of git); after
that everything works offline.

Questions and passages: retrieval models are trained on (question, passage) pairs, and
some expect a short prefix on one side. fastembed knows each model's convention, so we
call `query_embed` for questions and `passage_embed` for chunks, never mix them.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from fundrag import config


class Embedder(Protocol):
    """Anything that turns texts into normalised vectors. Tests use a tiny fake one."""

    name: str

    def passages(self, texts: list[str]) -> np.ndarray:
        """One row per text, each of length 1."""
        ...

    def query(self, text: str) -> np.ndarray:
        """One vector of length 1."""
        ...


def normalise(vectors: np.ndarray) -> np.ndarray:
    """Scale each row (or a single vector) to length 1, so dot product = cosine."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


class LocalEmbedder:
    """The real thing: a fastembed model on your CPU.

    The model is loaded only when first needed (it takes a second or two, and on the
    very first run it is downloaded), so that e.g. a missing index is reported at once.
    """

    def __init__(self, model_name: str | None = None):
        self.name = model_name or config.EMBED_MODEL
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from fastembed import TextEmbedding  # imported here: only needed when embedding

            config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
            self._model = TextEmbedding(self.name, cache_dir=str(config.MODELS_DIR))
        return self._model

    def passages(self, texts: list[str]) -> np.ndarray:
        vectors = np.array(list(self.model.passage_embed(texts, batch_size=32)), dtype=np.float32)
        return normalise(vectors)

    def query(self, text: str) -> np.ndarray:
        vector = np.array(next(iter(self.model.query_embed(text))), dtype=np.float32)
        return normalise(vector)

    def token_counts(self, texts: list[str]) -> list[int]:
        """Tokens per text as the model sees them, i.e. stopping at its limit (512)."""
        return [self.model.token_count(t) for t in texts]
