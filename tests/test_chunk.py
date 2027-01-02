"""Tests for the chunker (index/chunk.py): synthetic KIDs, plus a check on your real ones."""

from __future__ import annotations

from datetime import UTC, date, datetime
from itertools import pairwise

import pytest

from fundrag import config
from fundrag.index.chunk import MAX_CHARS, TABLE_KEYS, chunk_document, fund_name, split_text
from fundrag.parse.kid import Section
from fundrag.parse.pipeline import ParsedDocument

PRODUCT = (
    'iShares Core MSCI World UCITS ETF (the “Fund”), USD Accu (the "Share Class"), ISIN:\n'
    "IE00B4L5Y983, is authorised in Ireland"
)


def make_doc(sections: list[Section]) -> ParsedDocument:
    return ParsedDocument(
        doc_id="abc123", isin="IE00B4L5Y983", issuer="iShares", doc_type="priips_kid",
        language="en", doc_date=date(2026, 9, 3), source="test", raw_path="x.pdf",
        parser_version="test", parsed_at=datetime.now(UTC), n_pages=3, n_chars=5000,
        sections=sections, problems=[],
    )  # fmt: skip


def sec(key, text, level=1, parent=None, title=None, pages=(1, 1)) -> Section:
    return Section(key=key, level=level, parent=parent, title=title or key.title(),
                   page_start=pages[0], page_end=pages[1], text=text)  # fmt: skip


def test_fund_name_comes_from_the_product_section():
    doc = make_doc([sec("product", PRODUCT)])
    assert fund_name(doc) == "iShares Core MSCI World UCITS ETF, USD Accu"


def test_fund_name_falls_back_to_the_isin():
    doc = make_doc([sec("product", "Some unusual wording")])
    assert fund_name(doc) == "Fund with ISIN IE00B4L5Y983"


def test_short_text_stays_one_piece():
    assert split_text("One sentence.", max_chars=100) == ["One sentence."]


def test_long_text_is_cut_at_sentence_ends_with_overlap():
    # Ten sentences of 3 lines each; every sentence ends on a line ending with "."
    sentences = [f"Sentence {i} starts here\nand goes on\nand ends here." for i in range(10)]
    pieces = split_text("\n".join(sentences), max_chars=200)
    assert len(pieces) > 1
    assert all(len(p) <= 200 for p in pieces)
    for piece in pieces:
        assert piece.startswith("Sentence ") and piece.endswith("ends here.")  # whole sentences
    for before, after in pairwise(pieces):
        last_sentence = "\n".join(before.splitlines()[-3:])
        assert after.startswith(last_sentence)  # the overlap


def test_chunks_carry_fund_and_section_in_their_header():
    doc = make_doc([
        sec("preamble", "Key Information Document", level=0),
        sec("product", PRODUCT),
        sec("costs", "", title="What are the costs?", pages=(3, 3)),
        sec("costs_over_time", "Total costs 20 USD 180 USD", level=2, parent="costs",
            title="Costs over time", pages=(3, 3)),
    ])  # fmt: skip
    chunks = chunk_document(doc)
    assert [c.section_key for c in chunks] == ["product", "costs_over_time"]  # no empty ones
    costs = chunks[1]
    assert costs.chunk_id == "abc123:costs_over_time:0"
    assert costs.section_path == ["What are the costs?", "Costs over time"]
    assert (costs.doc_type, costs.issuer) == ("priips_kid", "iShares")
    assert (costs.isins, costs.scope) == (["IE00B4L5Y983"], "share_class")
    assert costs.header == (
        "Fund: iShares Core MSCI World UCITS ETF, USD Accu (ISIN IE00B4L5Y983)\n"
        "Section: What are the costs? > Costs over time (KID p. 3)"
    )
    assert costs.search_text.endswith("Total costs 20 USD 180 USD")
    assert costs.citation == "KID IE00B4L5Y983 (2026-09-03), p. 3"


def test_long_section_becomes_numbered_parts():
    long_text = "\n".join(f"Sentence number {i} of the objectives." for i in range(200))
    doc = make_doc([sec("product", PRODUCT), sec("objectives", long_text, level=2,
                                                 parent="what_is", title="Objectives")])
    parts = [c for c in chunk_document(doc) if c.section_key == "objectives"]
    assert len(parts) > 1
    assert [c.piece for c in parts] == list(range(len(parts)))
    assert "part 1)" in parts[0].header and f"part {len(parts)})" in parts[-1].header


def test_a_paragraph_without_line_ends_is_cut_inside_the_lines():
    """Xtrackers: sentences never end where a printed line ends."""
    text = "\n".join(["the index. The fund buys all shares of"] * 100)
    pieces = split_text(text)
    assert len(pieces) > 1 and all(len(p) <= MAX_CHARS for p in pieces)


def test_a_table_is_never_cut():
    table = "\n".join(f"Row {n}. 10,000 USD." for n in range(150))
    section = Section(key="performance_scenarios", level=1, parent=None, title="Performance",
                      page_start=2, page_end=2, text=table)  # fmt: skip
    chunks = chunk_document(make_doc([section]))
    assert len(table) > MAX_CHARS and [c.text for c in chunks] == [table]


# --- your real KIDs ----------------------------------------------------------------

KID_DIR = config.PROCESSED_DIR / "kid"
REAL = sorted(KID_DIR.glob("*.json")) if KID_DIR.exists() else []


@pytest.mark.skipif(not REAL, reason="no parsed KIDs yet")
@pytest.mark.parametrize("path", REAL, ids=lambda p: p.stem)
def test_real_kid_chunks(path):
    doc = ParsedDocument.model_validate_json(path.read_text(encoding="utf-8"))
    chunks = chunk_document(doc)
    assert not fund_name(doc).startswith("Fund with ISIN")  # the name was found
    assert all(0 < len(c.text) <= MAX_CHARS for c in chunks if c.section_key not in TABLE_KEYS)
    # Tables must never be cut in two: these sections are always exactly one chunk.
    for key in ("performance_scenarios", "costs_over_time", "composition_of_costs"):
        assert sum(c.section_key == key for c in chunks) == 1, key
