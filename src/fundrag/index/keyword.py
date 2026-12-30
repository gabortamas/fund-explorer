"""Keyword search with BM25: rank chunks by the words they share with the question.

BM25 ("Best Matching 25", Robertson and colleagues, 1990s) is the standard keyword
ranking, used by Elasticsearch, OpenSearch and Lucene. For a query q and a chunk d:

    score(q, d) = sum over query words t of   IDF(t) * tf * (k1 + 1)
                                               --------------------------------------
                                               tf + k1 * (1 - b + b * len(d) / avg_len)

- tf: how often t occurs in d. More is better, but with diminishing returns: the
  fraction approaches (k1 + 1) however large tf gets. k1 sets how fast it saturates.
- IDF(t) = ln(1 + (N - n_t + 0.5) / (n_t + 0.5)), with N chunks of which n_t contain t.
  Rare words count a lot, words in every chunk count almost nothing. In your corpus
  "costs" appears in hundreds of chunks, an ISIN in about 17, "scenario" in a few dozen.
- len(d) / avg_len: long chunks contain more words just by being long, so they are
  penalised a little. b sets how much (0 = not at all, 1 = fully).

k1 = 1.5 and b = 0.75 are the usual defaults; step 5 can tune them on your questions.

Why BM25 matters here even once we have embeddings (4c): fund names, ISINs and index
names ("MSCI World" vs "MSCI World Small Cap") are exact strings. Keyword search finds
them reliably; search by meaning tends to see all those near-identical KIDs as similar.

The index is built in memory each time it is loaded. For a few thousand chunks that takes
well under a second, so there is nothing to save to disk yet.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

from fundrag.index.base import Filters, Hit
from fundrag.index.chunk import Chunk, load_chunks

K1 = 1.5
B = 0.75

# Words so common in English that they carry no meaning for search.
STOPWORDS = frozenset((
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "could", "did",
    "do", "does", "for", "from", "had", "has", "have", "how", "i", "if", "in", "into", "is",
    "it", "its", "may", "might", "more", "most", "no", "not", "of", "on", "or", "our", "over",
    "per", "so", "such", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "those", "to", "under", "up", "was", "we", "were", "what", "when", "where",
    "which", "while", "who", "why", "will", "with", "would", "you", "your",
))  # fmt: skip

# Words: letters and digits, with decimal points and thousands commas kept inside numbers,
# so "0.20%" -> "0.20", "10,000" -> "10,000", "IE00B4L5Y983" -> "ie00b4l5y983".
_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


# Forms of a key word that the plural rule below cannot join. Kept short on purpose:
# every entry is a guess about language, and should come from a question that failed.
_SAME_WORD = {"risky": "risk", "riskier": "risk", "riskiest": "risk"}


def _fold_plural(word: str) -> str:
    """'costs' -> 'cost', 'fees' -> 'fee', 'policies' -> 'policy'. Deliberately crude.

    Real stemmers (e.g. Porter's) do much more; for search this simple rule catches the
    most common mismatch (question in singular, KID in plural) without surprises.
    """
    if word in _SAME_WORD:
        return _SAME_WORD[word]
    if len(word) <= 3 or not word.isalpha():
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Text -> list of search words: lower case, no stopwords, plurals folded."""
    words = _TOKEN.findall(text.lower())
    return [
        _fold_plural(w) for w in words if w not in STOPWORDS and (len(w) > 1 or w.isdigit())
    ]


class KeywordIndex:
    """BM25 over a list of chunks. Implements the `Retriever` protocol (index/base.py)."""

    def __init__(self, chunks: list[Chunk], k1: float = K1, b: float = B):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self._tf = [Counter(tokenize(c.search_text)) for c in chunks]  # word counts per chunk
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg_len = sum(self._len) / len(chunks) if chunks else 0.0
        df = Counter(word for tf in self._tf for word in tf)  # chunks containing each word
        n = len(chunks)
        self._idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    @classmethod
    def from_file(cls, path: Path | None = None) -> KeywordIndex:
        """Build the index from data/processed/chunks/chunks.jsonl (`fundrag chunk`)."""
        return cls(load_chunks(path))

    def _term_score(self, word: str, i: int) -> float:
        tf = self._tf[i].get(word, 0)
        if not tf:
            return 0.0
        norm = self.k1 * (1 - self.b + self.b * self._len[i] / self._avg_len)
        return self._idf[word] * tf * (self.k1 + 1) / (tf + norm)

    def search(self, query: str, k: int = 5, filters: Filters | None = None) -> list[Hit]:
        words = tokenize(query)
        scored = []
        for i, chunk in enumerate(self.chunks):
            if filters and not filters.allows(chunk):
                continue
            score = sum(self._term_score(w, i) for w in words)
            if score > 0:
                scored.append((score, i))
        scored.sort(key=lambda s: (-s[0], s[1]))  # best first; ties keep corpus order
        return [
            Hit(rank=r, score=round(score, 4), chunk=self.chunks[i])
            for r, (score, i) in enumerate(scored[:k], start=1)
        ]

    def explain(self, query: str, chunk_id: str) -> dict[str, float]:
        """How much each query word added to one chunk's score (for `--explain`)."""
        i = next(n for n, c in enumerate(self.chunks) if c.chunk_id == chunk_id)
        return {w: round(self._term_score(w, i), 3) for w in dict.fromkeys(tokenize(query))}
