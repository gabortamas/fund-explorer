"""Tests for the fund hierarchy (funds.py) and chunks that apply to several funds."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from fundrag import funds as F
from fundrag.index.base import Filters
from fundrag.index.chunk import Chunk
from fundrag.index.keyword import KeywordIndex
from fundrag.parse.kid import Section
from fundrag.parse.pipeline import ParsedDocument


def kid(isin: str, product: str, what_is: str) -> ParsedDocument:
    sections = [
        Section(key="product", level=1, parent=None, title="Product", page_start=1,
                page_end=1, text=product),
        Section(key="what_is", level=1, parent=None, title="What is this product?",
                page_start=1, page_end=1, text=what_is),
    ]  # fmt: skip
    return ParsedDocument(
        doc_id="doc1", isin=isin, issuer="iShares", doc_type="priips_kid", language="en",
        doc_date=date(2026, 9, 3), source="test", raw_path="x.pdf", parser_version="t",
        parsed_at=datetime.now(UTC), n_pages=3, n_chars=100, sections=sections, problems=[],
    )  # fmt: skip


PRODUCT = ('iShares Core MSCI World UCITS ETF (the “Fund”), USD Accu (the "Share Class"),\n'
           "ISIN: IE00B4L5Y983, is authorised in Ireland")  # fmt: skip
WHAT_IS = "Type: The Fund is a sub-fund of iShares III plc, an umbrella company"


def test_from_kid_reads_fund_share_class_and_umbrella():
    row = F.from_kid(kid("IE00B4L5Y983", PRODUCT, WHAT_IS))
    assert row.fund == "iShares Core MSCI World UCITS ETF"
    assert row.share_class == "USD Accu"
    assert row.umbrella == "iShares III plc"
    assert (row.issuer, row.source_doc_id) == ("iShares", "doc1")
    assert row.name == "iShares Core MSCI World UCITS ETF, USD Accu"


def test_from_kid_leaves_unknown_umbrella_empty():
    assert F.from_kid(kid("IE00B4L5Y983", PRODUCT, "Type: a fund")).umbrella == ""


def sc(isin, fund, umbrella, share_class="USD Accu"):
    return F.ShareClass(isin=isin, share_class=share_class, fund=fund, umbrella=umbrella,
                        issuer="iShares", source_doc_id="d")  # fmt: skip


TABLE = F.Funds([
    sc("IE01", "World", "iShares III plc"),
    sc("IE02", "World", "iShares III plc", "USD Dist"),
    sc("IE03", "Bonds", "iShares III plc"),
    sc("IE04", "S&P 500", "iShares VII plc"),
])  # fmt: skip


def test_any_level_resolves_to_share_classes():
    assert TABLE.isins("umbrella", "iShares III plc") == ["IE01", "IE02", "IE03"]
    assert TABLE.isins("fund", "World") == ["IE01", "IE02"]
    assert TABLE.isins("share_class", "IE04") == ["IE04"]
    assert TABLE.isins("issuer", "iShares") == ["IE01", "IE02", "IE03", "IE04"]
    assert TABLE.isins("share_class", "NOPE") == []


def test_tree_groups_by_umbrella_and_fund():
    tree = TABLE.umbrellas()
    assert [r.isin for r in tree["iShares III plc"]["World"]] == ["IE01", "IE02"]


def test_save_and_load(tmp_path):
    path = F.save(TABLE.rows, tmp_path / "funds.csv")
    assert {r.isin for r in F.Funds.load(path).rows} == {"IE01", "IE02", "IE03", "IE04"}


# --- a chunk that applies to a whole umbrella (the prospectus case) --------------------


def chunk(cid: str, isins: list[str], scope: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=cid, doc_id="p", doc_type="prospectus", issuer="iShares", isins=isins,
        scope=scope, fund_name="iShares III plc", doc_date=None, section_key="restrictions",
        section_path=["Investment restrictions"], page_start=40, page_end=41, piece=0,
        header="", text=text,
    )  # fmt: skip


def test_filter_matches_umbrella_chunks_for_any_of_their_funds():
    umbrella_text = chunk("c1", TABLE.isins("umbrella", "iShares III plc"), "umbrella",
                          "Securities lending is allowed up to 50%.")  # fmt: skip
    other = chunk("c2", ["IE04"], "fund", "Securities lending is not used.")
    index = KeywordIndex([umbrella_text, other])
    hits = index.search("securities lending", filters=Filters(isins=["IE02"]))
    assert [h.chunk.chunk_id for h in hits] == ["c1"]  # IE02 is in iShares III plc
    assert umbrella_text.citation == "prospectus iShares III plc (undated), pp. 40-41"


# --- your real data --------------------------------------------------------------------

REAL = F.funds_path().exists()


@pytest.mark.skipif(not REAL, reason="run `fundrag funds` first")
def test_real_table_names_everything():
    table = F.Funds.load()
    assert all(r.umbrella and r.share_class for r in table.rows)  # of every provider
    ishares = table.only(set(table.isins("issuer", "iShares")))
    assert len(ishares.rows) == 24
    assert len(ishares.umbrellas()) == 7
