"""Choose the passages Claude gets: recognise the fund, then search inside it.

The first version (step 4) searched everything at once and took the best 5. The
measurements of 5 and 26 December showed two faults, and this module repairs them:

- **The fund's name drowned the question.** Now the fund is recognised first
  (index/fundmatch.py), the search is limited to it, and its name is taken out of the
  search words. A question about two funds gets one search per fund.
- **The prospectus crowded out the KID.** A fund has about 17 KID chunks, but shares
  hundreds of prospectus chunks with its umbrella, so in one common ranking the KID
  rarely wins. The same happens inside the prospectus: a few pages describe your fund,
  hundreds apply to every fund. So the text is sorted into three "shelves", each is
  searched separately, and each gets its own places:

      the fund's KID                                                best 3
      the prospectus, pages about this fund (description, fees)     best 2
      the prospectus, pages about every fund (risks, dealing, tax)  best 2

  A fund with only a KID gets its best 5.

    question -> which funds? -> per fund: search each shelf, take its best
             -> merge passages with identical text -> number them [1], [2], ...

A question that names no fund ("Can I lose all my money?") is searched across all funds,
with the same three shelves.

It is still plain code with a fixed recipe. What it cannot do, such as looking again when
the first passages do not answer the question, is left to the agent (step 6).
"""

from __future__ import annotations

from pydantic import BaseModel

from fundrag.index.base import Filters, Hit, Retriever
from fundrag.index.chunk import Chunk
from fundrag.index.dedupe import Passage, merge_duplicates
from fundrag.index.fundmatch import FundMatcher, FundMention

K = 5  # passages for a fund that has only one shelf (a KID and no prospectus)
Shelf = tuple[str, str]  # (document type, scope)
PLACES: dict[Shelf, int] = {  # with several shelves; for K = 5
    ("priips_kid", "share_class"): 3,
    ("prospectus", "fund"): 2,
    ("prospectus", "umbrella"): 2,
}
SEARCH_DEPTH = 25  # results fetched per search, before merging duplicates
MAX_FUNDS = 4  # at most this many funds searched one by one


class Retrieved(BaseModel):
    passages: list[Passage]
    mentions: list[FundMention] = []  # the funds recognised in the question
    query: str  # the words really searched for
    not_searched: list[str] = []  # names of recognised funds beyond MAX_FUNDS


def _places(shelves: set[Shelf], k: int) -> dict[Shelf, int]:
    """How many passages each shelf gets, KID first."""
    if len(shelves) == 1:
        return dict.fromkeys(shelves, k)
    order = [s for s in PLACES if s in shelves] + sorted(shelves - PLACES.keys())
    return {s: max(1, round(PLACES.get(s, 2) * k / K)) for s in order}


def _search_one(
    query: str, retriever: Retriever, corpus: list[Chunk] | None, filters: Filters, k: int
) -> list[Passage]:
    """The best passages under one filter, shared out between the shelves."""
    if corpus is None:  # shelves unknown: one common ranking
        return merge_duplicates(retriever.search(query, k=SEARCH_DEPTH, filters=filters), k=k)
    allowed = [c for c in corpus if filters.allows(c)]
    passages: list[Passage] = []
    for shelf, places in _places({(c.doc_type, c.scope) for c in allowed}, k).items():
        only = filters.model_copy(update={"doc_types": [shelf[0]], "scopes": [shelf[1]]})
        hits = retriever.search(query, k=SEARCH_DEPTH, filters=only)
        on_shelf = [c for c in allowed if (c.doc_type, c.scope) == shelf]
        passages += merge_duplicates(hits, k=places, corpus=on_shelf)
    return passages


def _join(lists: list[list[Passage]]) -> list[Passage]:
    """One numbered list; a text found for two funds becomes one passage for both."""
    chunks: dict[str, list[Chunk]] = {}
    for passages in lists:
        for p in passages:
            group = chunks.setdefault(" ".join(p.text.split()), [])
            group += [c for c in p.chunks if c not in group]
    return [Passage(n=n, chunks=group) for n, group in enumerate(chunks.values(), 1)]


def retrieve(
    question: str,
    retriever: Retriever,
    corpus: list[Chunk] | None,
    *,
    matcher: FundMatcher | None = None,
    filters: Filters | None = None,
    k: int = K,
) -> Retrieved:
    """The passages for one question. `k` (see K) counts per fund: two funds, twice as many.

    `filters` are the user's own (`--isin`); they win over funds named in the question,
    but the names are still taken out of the search words.
    """
    filters = filters or Filters()
    match = matcher.match(question) if matcher else None
    mentions = match.mentions if match else []
    query = match.rest if mentions else question

    if filters.isins:
        isins = list(filters.isins)
    else:
        isins = list(dict.fromkeys(i for m in mentions for i in m.isins))
    searched, left_out = isins[:MAX_FUNDS], isins[MAX_FUNDS:]
    if not searched:
        found = [_search_one(query, retriever, corpus, filters, k)]
    else:
        found = [
            _search_one(query, retriever, corpus, filters.model_copy(update={"isins": [i]}), k)
            for i in searched
        ]
    names = {i: n for m in mentions for i, n in zip(m.isins, m.names, strict=True)}
    return Retrieved(passages=_join(found), mentions=mentions, query=query,
                     not_searched=[names.get(i, i) for i in left_out])  # fmt: skip


def retrieve_plain(
    question: str,
    retriever: Retriever,
    corpus: list[Chunk],
    *,
    filters: Filters | None = None,
    k: int = K,
) -> Retrieved:
    """The first version of step 4, kept so that `fundrag bench` can compare against it."""
    hits: list[Hit] = retriever.search(question, k=SEARCH_DEPTH, filters=filters)
    if filters:
        corpus = [c for c in corpus if filters.allows(c)]
    return Retrieved(passages=merge_duplicates(hits, k=k, corpus=corpus), query=question)
