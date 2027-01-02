"""Hybrid search: run keyword and meaning search, and merge their rankings.

The two searches fail in different places. Keyword search finds exact strings (ISINs,
"MSCI World Small Cap") but misses other wordings; search by meaning finds other
wordings but blurs near-identical KIDs together. Merging them usually beats either.

How to merge? The scores cannot simply be added: a BM25 score of 8.3 and a cosine of
0.71 are on unrelated scales. Reciprocal Rank Fusion (Cormack, Clarke and Buettcher,
2009) ignores the scores and uses only the ranks:

    RRF(chunk) = sum over the searches of  1 / (60 + rank of the chunk in that search)

A chunk ranked 1st by one search gets 1/61 = 0.0164 from it; 10th gets 1/70 = 0.0143;
not found gets 0. So a chunk that both searches place fairly high beats one that only
one search loves. The constant 60 (from the paper) damps the gap between rank 1 and 2;
smaller values trust the top ranks more. Step 5 can check it on your questions.
"""

from __future__ import annotations

from collections import defaultdict

from fundrag.index.base import Filters, Hit, Retriever

RRF_K = 60
DEPTH = 50  # how many results to take from each search before merging


def reciprocal_rank_fusion(
    rankings: dict[str, list[Hit]], k: int = 5, rrf_k: int = RRF_K
) -> list[Hit]:
    """Merge ranked lists (name -> hits) into one; each hit remembers its ranks."""
    score: dict[str, float] = defaultdict(float)
    ranks: dict[str, dict[str, int]] = defaultdict(dict)
    chunks = {}
    for name, hits in rankings.items():
        for hit in hits:
            cid = hit.chunk.chunk_id
            score[cid] += 1 / (rrf_k + hit.rank)
            ranks[cid][name] = hit.rank
            chunks[cid] = hit.chunk
    best = sorted(score, key=lambda cid: (-score[cid], min(ranks[cid].values())))[:k]
    return [
        Hit(rank=r, score=round(score[cid], 5), chunk=chunks[cid], ranks=ranks[cid])
        for r, cid in enumerate(best, start=1)
    ]


class HybridIndex:
    """Keyword + meaning, merged with RRF. Implements the `Retriever` protocol."""

    def __init__(self, keyword: Retriever, meaning: Retriever, depth: int = DEPTH):
        self.keyword, self.meaning, self.depth = keyword, meaning, depth

    def search(self, query: str, k: int = 5, filters: Filters | None = None) -> list[Hit]:
        return reciprocal_rank_fusion(
            {
                "keyword": self.keyword.search(query, k=self.depth, filters=filters),
                "meaning": self.meaning.search(query, k=self.depth, filters=filters),
            },
            k=k,
        )


def open_retriever(method: str, only: set[str] | None = None) -> Retriever:
    """The search the CLI (and later the RAG step) asks for: keyword, meaning or hybrid.
    `only`: as if the collection held nothing but these share classes (for the test sets)."""
    from fundrag.index.chunk import load_chunks
    from fundrag.index.keyword import KeywordIndex

    if method not in ("keyword", "meaning", "hybrid"):
        raise ValueError(f"Unknown search method {method!r}: use keyword, meaning or hybrid")
    chunks = load_chunks()
    keyword = KeywordIndex([c for c in chunks if only is None or only & set(c.isins)])
    if method == "keyword":
        return keyword

    from fundrag.index.embed import LocalEmbedder
    from fundrag.index.semantic import SemanticIndex

    meaning = SemanticIndex.load(LocalEmbedder(), chunks)  # StaleIndexError if not built
    meaning = meaning if only is None else meaning.only(only)
    return meaning if method == "meaning" else HybridIndex(keyword, meaning)
