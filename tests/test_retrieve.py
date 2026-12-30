"""Tests for choosing the passages (rag/retrieve.py), with the real keyword search."""

from __future__ import annotations

from fundrag.funds import Funds, ShareClass
from fundrag.index.base import Filters
from fundrag.index.chunk import Chunk
from fundrag.index.fundmatch import FundMatcher
from fundrag.index.keyword import KeywordIndex
from fundrag.rag.retrieve import retrieve, retrieve_plain

A, B, C = "IE0000000001", "IE0000000002", "IE0000000003"
NAMES = {A: "Alpha World UCITS ETF", B: "Beta Bond UCITS ETF", C: "Gamma Tech UCITS ETF"}


def kid(isin: str, key: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{isin}:{key}:0", doc_id=isin, doc_type="priips_kid", issuer="T",
        isins=[isin], fund_name=NAMES[isin], doc_date=None, section_key=key,
        section_path=[key], page_start=1, page_end=1, piece=0,
        header=f"Fund: {NAMES[isin]}", text=text,
    )  # fmt: skip


def prospectus(n: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"p:risk:{n}", doc_id="p", doc_type="prospectus", issuer="T", isins=[A, B],
        scope="umbrella", fund_name="U plc", doc_date=None, section_key=f"risk_{n}",
        section_path=["risk"], page_start=n + 1, page_end=n + 1, piece=n,
        header="Applies to: every fund", text=text,
    )  # fmt: skip


CORPUS = [
    *(kid(i, "risk", f"The risk class is {n} out of 7.") for n, i in enumerate(NAMES, 3)),
    *(kid(i, "costs", f"Ongoing costs are 0.{n}% a year.") for n, i in enumerate(NAMES, 1)),
    *(kid(i, "investor", "Investors must be able to bear losses at any risk.") for i in NAMES),
    # many prospectus chunks that all speak of risk, as in the real one
    *(prospectus(n, f"Risk risk risk: risk factor number {n} is a risk.") for n in range(12)),
]
CORPUS.append(prospectus(20, "Investment policy: the Fund buys shares.").model_copy(
    update={"isins": [A], "scope": "fund", "fund_name": NAMES[A]}))  # fmt: skip
INDEX = KeywordIndex(CORPUS)
MATCHER = FundMatcher(Funds([
    ShareClass(isin=i, share_class="", fund=n, umbrella="U plc", issuer="T", source_doc_id=i)
    for i, n in NAMES.items()
]))  # fmt: skip


def sections(found, isin=None):
    return [c.section_key for p in found.passages for c in p.chunks
            if isin is None or c.isins == [isin]]  # fmt: skip


def test_plain_search_lets_the_prospectus_crowd_out_the_kid():
    """The fault this module repairs, kept as a test so it cannot come back unnoticed."""
    found = retrieve_plain("risk", INDEX, CORPUS)
    assert not any(c.doc_type == "priips_kid" for p in found.passages for c in p.chunks)


def test_kid_and_prospectus_each_get_their_places():
    found = retrieve("What is the risk class of Alpha World?", INDEX, CORPUS, matcher=MATCHER)
    types = [p.chunks[0].doc_type for p in found.passages]
    assert types.count("prospectus") == 2 and 1 <= types.count("priips_kid") <= 3
    assert "risk" in sections(found, A)
    assert found.query == "What is the risk class of ?"


def test_the_funds_own_prospectus_pages_get_places_too():
    # "risk" fills every other prospectus chunk; the fund's own page has only "policy".
    found = retrieve("risk policy of Alpha World", INDEX, CORPUS, matcher=MATCHER)
    assert any(c.scope == "fund" for p in found.passages for c in p.chunks)


def test_only_the_named_fund_is_searched():
    found = retrieve("risk class of Alpha World", INDEX, CORPUS, matcher=MATCHER)
    kids = {i for p in found.passages for c in p.chunks if c.doc_type == "priips_kid"
            for i in c.isins}  # fmt: skip
    assert kids == {A}


def test_a_comparison_finds_both_funds():
    found = retrieve("Is Alpha World riskier than Gamma Tech?", INDEX, CORPUS, matcher=MATCHER)
    assert "risk" in sections(found, A) and "risk" in sections(found, C)
    assert [p.n for p in found.passages] == list(range(1, len(found.passages) + 1))


def test_a_text_shared_by_two_funds_is_one_passage():
    found = retrieve("losses at any risk: Alpha World or Beta Bond?", INDEX, CORPUS,
                     matcher=MATCHER)  # fmt: skip
    shared = [p for p in found.passages if p.chunks[0].section_key == "investor"]
    assert len(shared) == 1 and shared[0].isins == [A, B]


def test_fund_without_prospectus_gives_all_places_to_the_kid():
    found = retrieve("risk costs losses of Gamma Tech", INDEX, CORPUS, matcher=MATCHER)
    assert {p.chunks[0].doc_type for p in found.passages} == {"priips_kid"}
    assert len(found.passages) == 3  # everything there is


def test_no_fund_named_searches_all_funds():
    found = retrieve("losses", INDEX, CORPUS, matcher=MATCHER)
    assert found.mentions == [] and found.query == "losses"
    assert found.passages[0].isins == [A, B, C]


def test_the_users_own_filter_wins_over_the_name():
    found = retrieve("risk class of Alpha World", INDEX, CORPUS, matcher=MATCHER,
                     filters=Filters(isins=[C]))  # fmt: skip
    assert {i for p in found.passages for i in p.isins} == {C}


def test_too_many_funds_are_reported_not_dropped_silently(monkeypatch):
    monkeypatch.setattr("fundrag.rag.retrieve.MAX_FUNDS", 2)
    found = retrieve("risk of Alpha World, Beta Bond and Gamma Tech", INDEX, CORPUS,
                     matcher=MATCHER)  # fmt: skip
    assert found.not_searched == ["Gamma Tech UCITS ETF"]
