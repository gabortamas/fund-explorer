"""Tests for search by meaning (index/semantic.py, index/embed.py) and hybrid (index/hybrid.py).

The real model is not needed: FakeEmbedder maps words to a few "concepts" (so "lose"
and "loss" land on the same axis, like synonyms in a real model) and counts them.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from fundrag import config
from fundrag.index.base import Filters, Hit
from fundrag.index.chunk import Chunk
from fundrag.index.embed import normalise
from fundrag.index.hybrid import HybridIndex, reciprocal_rank_fusion
from fundrag.index.semantic import SemanticIndex, StaleIndexError

CONCEPTS = {
    "lose": 0, "loss": 0, "losses": 0,
    "cost": 1, "costs": 1, "fee": 1, "fees": 1, "charges": 1,
    "risk": 2, "risky": 2, "volatile": 2,
    "emerging": 3, "em": 3,
}  # fmt: skip


class FakeEmbedder:
    def __init__(self, name: str = "fake-model"):
        self.name = name

    def _vector(self, text: str) -> np.ndarray:
        v = np.zeros(len(set(CONCEPTS.values())), dtype=np.float32)
        for word in re.findall(r"[a-z]+", text.lower()):
            if word in CONCEPTS:  # other words carry no meaning in this toy model
                v[CONCEPTS[word]] += 1
        return normalise(v)

    def passages(self, texts: list[str]) -> np.ndarray:
        return np.array([self._vector(t) for t in texts])

    def query(self, text: str) -> np.ndarray:
        return self._vector(text)


def make_chunk(n: int, text: str, isin: str = "IE0000000001", key: str = "sec") -> Chunk:
    return Chunk(
        chunk_id=f"doc{n}:{key}:0", doc_id=f"doc{n}", doc_type="priips_kid", issuer="Test",
        isins=[isin], fund_name="", doc_date=None, section_key=key, section_path=[key],
        page_start=1, page_end=1, piece=0, header="", text=text,
    )  # fmt: skip


CHUNKS = [
    make_chunk(0, "ongoing charges and fees", key="costs"),
    make_chunk(1, "you could suffer a loss of your investment", key="risk"),
    make_chunk(2, "EM equities are volatile", isin="IE0000000002", key="risk"),
]


# --- embeddings ----------------------------------------------------------------------


def test_normalise_gives_length_one_and_survives_zero_vectors():
    m = normalise(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(m[0], [0.6, 0.8])
    assert np.allclose(m[1], [0.0, 0.0])


# --- search by meaning -----------------------------------------------------------------


def test_meaning_search_finds_other_wordings():
    index = SemanticIndex.build(CHUNKS, FakeEmbedder())
    assert index.search("Can I lose money?", k=1)[0].chunk.chunk_id == "doc1:risk:0"
    assert index.search("what are the costs", k=1)[0].chunk.chunk_id == "doc0:costs:0"
    assert index.search("emerging markets", k=1)[0].chunk.chunk_id == "doc2:risk:0"


def test_meaning_scores_are_cosines_best_first():
    hits = SemanticIndex.build(CHUNKS, FakeEmbedder()).search("fees", k=3)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0 <= s <= 1.0 for s in scores)
    assert [h.rank for h in hits] == [1, 2, 3]


def test_meaning_search_respects_filters():
    index = SemanticIndex.build(CHUNKS, FakeEmbedder())
    hits = index.search("volatile emerging", k=5, filters=Filters(isins=["IE0000000001"]))
    assert {i for h in hits for i in h.chunk.isins} == {"IE0000000001"}
    assert len(hits) == 2  # never more than the filter allows
    assert index.search("x", filters=Filters(isins=["NOPE"])) == []


def test_save_and_load_round_trip(tmp_path):
    built = SemanticIndex.build(CHUNKS, FakeEmbedder())
    built.save(tmp_path)
    loaded = SemanticIndex.load(FakeEmbedder(), CHUNKS, index_dir=tmp_path)
    assert np.allclose(loaded.vectors, built.vectors)
    meta = json.loads((tmp_path / "vectors.json").read_text())
    assert meta["model"] == "fake-model" and meta["chunk_ids"][0] == "doc0:costs:0"


def test_load_refuses_when_chunks_or_model_changed(tmp_path):
    SemanticIndex.build(CHUNKS, FakeEmbedder()).save(tmp_path)
    with pytest.raises(StaleIndexError, match="chunks changed"):
        SemanticIndex.load(FakeEmbedder(), CHUNKS[:2], index_dir=tmp_path)
    with pytest.raises(StaleIndexError, match="other-model"):
        SemanticIndex.load(FakeEmbedder("other-model"), CHUNKS, index_dir=tmp_path)
    with pytest.raises(StaleIndexError, match="fundrag embed"):
        SemanticIndex.load(FakeEmbedder(), CHUNKS, index_dir=tmp_path / "empty")


# --- reciprocal rank fusion ------------------------------------------------------------


def hits(*chunk_numbers: int) -> list[Hit]:
    return [
        Hit(rank=r, score=0.0, chunk=make_chunk(n, "")) for r, n in enumerate(chunk_numbers, 1)
    ]


def test_rrf_scores_are_sums_of_one_over_60_plus_rank():
    merged = reciprocal_rank_fusion({"a": hits(1, 2), "b": hits(2, 1)}, k=2)
    assert merged[0].score == pytest.approx(1 / 61 + 1 / 62, abs=1e-5)


def test_rrf_prefers_a_chunk_both_searches_like():
    # chunk 1 is first in one list only; chunk 2 is second in both.
    merged = reciprocal_rank_fusion({"keyword": hits(1, 2), "meaning": hits(3, 2)}, k=3)
    assert merged[0].chunk.chunk_id == "doc2:sec:0"
    assert merged[0].ranks == {"keyword": 2, "meaning": 2}
    assert [h.rank for h in merged] == [1, 2, 3]


def test_hybrid_merges_keyword_and_meaning():
    class Fixed:
        def __init__(self, result):
            self.result = result

        def search(self, query, k=5, filters=None):
            return self.result[:k]

    hybrid = HybridIndex(Fixed(hits(1, 2, 3)), Fixed(hits(3, 4)))
    top = hybrid.search("anything", k=2)
    assert top[0].chunk.chunk_id == "doc3:sec:0"  # found by both
    assert top[0].ranks == {"keyword": 3, "meaning": 1}


# --- the real model, on your laptop ----------------------------------------------------

REAL = (config.INDEX_DIR / "vectors.json").exists()


@pytest.mark.skipif(not REAL, reason="run `fundrag embed` first")
def test_real_meaning_search_understands_losing_money():
    from fundrag.index.embed import LocalEmbedder

    index = SemanticIndex.load(LocalEmbedder())
    texts = [h.chunk.text.lower() for h in index.search("Can I lose all my money?", k=5)]
    assert any("lose" in t or "loss" in t for t in texts)
