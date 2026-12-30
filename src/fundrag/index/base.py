"""What every kind of search returns, so the RAG step does not care which search ran.

Step 4 builds three searches: keyword (BM25, 4b), meaning (embeddings, 4c) and the two
combined (hybrid, 4c). Each takes a question and returns a ranked list of `Hit`s. The
`Retriever` below is a *Protocol*: a written promise of which method a class offers.
Python does not enforce it at run time, but the editor and the type checker do, and it
documents the contract in one place.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel

from fundrag.index.chunk import Chunk


class Hit(BaseModel):
    rank: int  # 1 = best
    score: float  # only comparable within one search method, not across methods
    chunk: Chunk
    ranks: dict[str, int] = {}  # hybrid only: e.g. {"keyword": 3, "meaning": 1}


class Filters(BaseModel):
    """Restrict a search to some chunks before ranking ("metadata filtering").

    The KIDs of one issuer are nearly identical, so a question about one fund can easily
    pull in the same paragraph from 23 others. When the fund is known (the user picked
    it, or the agent worked it out), filtering by ISIN removes that problem entirely.
    """

    isins: list[str] | None = None  # only text that applies to at least one of these
    section_keys: list[str] | None = None  # only these sections, e.g. ["composition_of_costs"]
    doc_types: list[str] | None = None  # only these document types
    scopes: list[str] | None = None  # only text about a "share_class", "fund" or "umbrella"

    def allows(self, chunk: Chunk) -> bool:
        return (
            (not self.isins or not set(chunk.isins).isdisjoint(self.isins))
            and (not self.section_keys or chunk.section_key in self.section_keys)
            and (not self.doc_types or chunk.doc_type in self.doc_types)
            and (not self.scopes or chunk.scope in self.scopes)
        )


class Retriever(Protocol):
    def search(self, query: str, k: int = 5, filters: Filters | None = None) -> list[Hit]:
        """The k best chunks for the query, best first."""
        ...
