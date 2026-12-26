"""Merge search results whose text is word-for-word the same in several funds' KIDs.

Why: the KIDs of one issuer repeat whole sections. Of the 24 "Intended retail investor"
sections, all 24 are identical; the 24 risk-indicator sections are 6 distinct texts (one
per risk class). A question that names no fund ("Can I lose all my money?") then gets
the same paragraph from five funds as its top five results, and nothing else.

What: results with the same text (ignoring spacing and line breaks) become one
`Passage` that remembers every fund it came from. Only identical texts are merged, so
two risk sections that differ in a single digit (the risk class) stay apart. The merged
passage keeps the best rank of its copies.

The passages are numbered [1], [2], ... in the order Claude will see them; the answer
cites them by these numbers.
"""

from __future__ import annotations

from pydantic import BaseModel

from fundrag.index.base import Hit
from fundrag.index.chunk import Chunk


class Passage(BaseModel):
    n: int  # its number in the answer: [1], [2], ...
    chunks: list[Chunk]  # every copy of this text, best-ranked first

    @property
    def text(self) -> str:
        return self.chunks[0].text

    @property
    def section_title(self) -> str:
        return self.chunks[0].section_title

    @property
    def isins(self) -> list[str]:
        return list(dict.fromkeys(i for c in self.chunks for i in c.isins))

    @property
    def source(self) -> str:
        """A short reference: one document, or 'identical in N KIDs'."""
        first = self.chunks[0]
        if len(self.chunks) == 1:  # one document (a prospectus chunk may cover many funds)
            return f"{first.fund_name}: {first.citation}"
        pages = sorted({c.page_start for c in self.chunks})
        page = f"p. {pages[0]}" if len(pages) == 1 else "pp. " + ", ".join(map(str, pages))
        kind = {"priips_kid": "KIDs"}.get(first.doc_type, f"{first.doc_type}s")
        return f"identical text in the {kind} of {len(self.isins)} funds, {page}"


def _key(chunk: Chunk) -> str:
    return " ".join(chunk.text.split())


def merge_duplicates(
    hits: list[Hit], k: int = 5, corpus: list[Chunk] | None = None
) -> list[Passage]:
    """Group hits with identical text; return at most k passages, best first.

    With `corpus`, each passage also collects the identical copies the search did not
    return: if a paragraph is the same in all 24 KIDs but only one copy made the top
    results, the passage still says "identical in 24 KIDs". Pass the corpus already
    restricted by any fund filter, so the copies stay within the funds asked about.
    """
    groups: dict[str, list[Chunk]] = {}
    for hit in sorted(hits, key=lambda h: h.rank):
        groups.setdefault(_key(hit.chunk), []).append(hit.chunk)
    best = list(groups.items())[:k]
    if corpus:
        wanted = {key for key, _ in best}
        for chunk in corpus:
            key = _key(chunk)
            if key in wanted and chunk not in groups[key]:
                groups[key].append(chunk)
    return [Passage(n=n, chunks=groups[key]) for n, (key, _) in enumerate(best, 1)]
