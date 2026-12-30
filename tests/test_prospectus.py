"""Tests for prospectuses: parsing (parse/prospectus.py), registering (documents.py) and
chunking with fund scope (index/chunk_prospectus.py), on a made-up 4-page prospectus."""

from __future__ import annotations

from datetime import date

import pytest

from fundrag import config, documents
from fundrag import funds as F
from fundrag.index.base import Filters
from fundrag.index.chunk_prospectus import chunk_prospectus, split_lines
from fundrag.index.keyword import KeywordIndex
from fundrag.parse.prospectus import Line, document_date, parse_pages, read_contents, read_fees

PAGES = [
    # page 1: cover and table of contents
    (
        "iShares III Public Limited Company\nProspectus\nDated 30 November 2026\n"
        "TABLE OF CONTENTS\n"
        "FUND DESCRIPTIONS ........................ 2\n"
        "RISK FACTORS ............................. 3\n"
        "SCHEDULE VIII ............................ 4\n"
        "1\nNM1126U-6155415-1/4"
    ),
    # page 2: two fund descriptions
    (
        "FUND DESCRIPTIONS\nThe following are the investment objectives of each Fund.\n"
        "iShares Core MSCI World UCITS ETF\nInvestment Objective\n"
        "The Fund aims to track the MSCI World Index.\n"
        "iShares Core MSCI Europe UCITS ETF EUR (Acc)\nInvestment Objective\n"
        "The Fund aims to track the MSCI Europe Index.\n2\nNM1126U-6155415-2/4"
    ),
    # page 3: an umbrella-wide section
    (
        "RISK FACTORS\nA Fund may engage in securities lending.\n"
        "Securities lending carries counterparty risk.\n3\nNM1126U-6155415-3/4"
    ),
    # page 4: a sustainability annex for a fund that is not in the corpus
    (
        "SCHEDULE VIII\nPre-contractual disclosure\n"
        "Product name: iShares MSCI World ESG UCITS ETF\nIt promotes ESG characteristics.\n4"
    ),
]

TABLE = F.Funds([
    F.ShareClass(isin="IE00B4L5Y983", share_class="USD Accu",
                 fund="iShares Core MSCI World UCITS ETF", umbrella="iShares III plc",
                 issuer="iShares", source_doc_id="k1"),
    F.ShareClass(isin="IE00B4K48X80", share_class="EUR Accu",
                 fund="iShares Core MSCI Europe UCITS ETF EUR (Acc)",
                 umbrella="iShares III plc", issuer="iShares", source_doc_id="k2"),
    F.ShareClass(isin="IE00B5BMR087", share_class="USD Accu",
                 fund="iShares Core S&P 500 UCITS ETF", umbrella="iShares VII plc",
                 issuer="iShares", source_doc_id="k3"),
])  # fmt: skip


def parsed():
    return parse_pages(PAGES, doc_id="p1", issuer="iShares", umbrella="iShares III plc",
                       source="test", raw_path="x.pdf")  # fmt: skip


# --- parsing -----------------------------------------------------------------------------


def test_date_and_contents():
    assert document_date(PAGES) == date(2026, 11, 30)
    assert read_contents(PAGES) == [("FUND DESCRIPTIONS", 2), ("RISK FACTORS", 3),
                                    ("SCHEDULE VIII", 4)]  # fmt: skip


def test_sections_follow_the_contents_and_split_by_fund():
    doc = parsed()
    keys = [s.key for s in doc.sections]
    assert keys == [
        "cover",
        "fund_descriptions",
        "fund_descriptions/ishares_core_msci_world_ucits_etf",
        "fund_descriptions/ishares_core_msci_europe_ucits_etf_eur_acc",
        "risk_factors",
        "schedule_viii",
        "schedule_viii/ishares_msci_world_esg_ucits_etf",
    ]
    world = doc.sections[2]
    assert world.fund == "iShares Core MSCI World UCITS ETF" and world.level == 2
    assert world.text == "Investment Objective\nThe Fund aims to track the MSCI World Index."
    assert (world.page_start, world.page_end) == (2, 2)
    assert not any("not found" in p for p in doc.problems)  # (a tiny test PDF: "little text")
    assert doc.funds_described() == ["iShares Core MSCI World UCITS ETF",
                                     "iShares Core MSCI Europe UCITS ETF EUR (Acc)"]  # fmt: skip


def test_footers_are_removed():
    risk = next(s for s in parsed().sections if s.key == "risk_factors")
    assert not any(line.text in ("3", "NM1126U-6155415-3/4") for line in risk.lines)


def test_missing_heading_is_reported_not_fatal():
    pages = [PAGES[0].replace("RISK FACTORS ....", "RISK FACTORZ ...."), *PAGES[1:]]
    doc = parse_pages(pages, doc_id="p", issuer="i", umbrella="u", source="s", raw_path="x")
    assert any("RISK FACTORZ" in p for p in doc.problems)


# --- chunking with fund scope ------------------------------------------------------------


def test_each_chunk_knows_which_funds_it_applies_to():
    chunks = {c.section_key: c for c in chunk_prospectus(parsed(), TABLE, max_chars=1800)}
    world = chunks["fund_descriptions/ishares_core_msci_world_ucits_etf"]
    assert (world.isins, world.scope) == (["IE00B4L5Y983"], "fund")
    risk = chunks["risk_factors"]
    assert (sorted(risk.isins), risk.scope) == (["IE00B4K48X80", "IE00B4L5Y983"], "umbrella")
    assert "IE00B5BMR087" not in risk.isins  # S&P 500 is in another umbrella
    assert "schedule_viii/ishares_msci_world_esg_ucits_etf" not in chunks  # not your fund
    assert "cover" not in chunks
    assert risk.header.startswith("Document: iShares III plc prospectus (2026-11-30)\n"
                                  "Applies to: every fund of iShares III plc")  # fmt: skip
    assert risk.citation == "iShares III plc prospectus (2026-11-30), p. 3"


def test_fund_filter_never_returns_another_funds_description():
    index = KeywordIndex(chunk_prospectus(parsed(), TABLE))
    hits = index.search("investment objective track index", k=10,
                        filters=Filters(isins=["IE00B4K48X80"]))  # Core MSCI Europe  # fmt: skip
    keys = {h.chunk.section_key for h in hits}
    assert "fund_descriptions/ishares_core_msci_europe_ucits_etf_eur_acc" in keys
    assert "fund_descriptions/ishares_core_msci_world_ucits_etf" not in keys


def test_prospectus_of_an_umbrella_without_your_funds_gives_no_chunks():
    doc = parse_pages(PAGES, doc_id="p", issuer="iShares", umbrella="iShares IV plc",
                      source="s", raw_path="x")  # fmt: skip
    assert chunk_prospectus(doc, TABLE) == []


# --- the fee table ---------------------------------------------------------------------

HEADER = ["Fund", "Fund / Share Classes", "TER"]
FEE_TABLES = [
    (3, [HEADER, ["iShares Core MSCI World\nUCITS ETF", "Unhedged Share Classes", "0.20%"]]),
    # the next page starts in the middle of the same fund: no name in the first cell
    (4, [HEADER, [None, "Currency Hedged Share Classes", "Up to 1.00%*"],
         ["iShares Core MSCI Europe UCITS ETF EUR (Acc)", "Unhedged Fund", "0.12%"]]),
    (4, [["Country", "Agent", "City"], ["Austria", "Bank", "100%"]]),  # another table
]  # fmt: skip


def test_each_fee_stays_with_its_fund():
    assert [(f.fund, f.ter, f.page) for f in read_fees(FEE_TABLES)] == [
        ("iShares Core MSCI World UCITS ETF", "0.20%", 3),
        ("iShares Core MSCI World UCITS ETF", "Up to 1.00%*", 4),
        ("iShares Core MSCI Europe UCITS ETF EUR (Acc)", "0.12%", 4),
    ]


def test_fee_rows_become_one_chunk_per_fund_and_leave_the_common_text():
    # As plain text, the fee of MSCI World stands above its name: easy to misread.
    fees_page = (
        "FUND EXPENSES\nThe Company employs a single flat fee for each Fund.\n"
        "Fund Fund / Share Classes TER\n"
        "Unhedged Share Classes 0.20%\niShares Core MSCI World\nUCITS ETF\n"
        "Currency Hedged Share Classes Up to 1.00%*\n"
        "iShares Core MSCI Europe UCITS ETF EUR (Acc) Unhedged Fund 0.12%\n"
        "* For the current TER see the KID.\nThe Manager pays the auditors.\n3"
    )
    pages = [PAGES[0].replace("RISK FACTORS .", "FUND EXPENSES "), PAGES[1], fees_page, PAGES[3]]
    doc = parse_pages(pages, doc_id="p", issuer="iShares", umbrella="iShares III plc",
                      source="s", raw_path="x")  # fmt: skip
    doc.fees = [f.model_copy(update={"page": 3}) for f in read_fees(FEE_TABLES)]
    chunks = {c.section_key: c for c in chunk_prospectus(doc, TABLE)}
    world = chunks["fund_expenses/ishares_core_msci_world_ucits_etf"]
    assert world.isins == ["IE00B4L5Y983"] and world.scope == "fund"
    assert "- Unhedged Share Classes: 0.20%" in world.text and "0.12%" not in world.text
    assert "* For the current TER" in world.text
    common = chunks["fund_expenses"]
    assert "%" not in common.text and "single flat fee" in common.text
    assert "The Manager pays the auditors." in common.text


def test_split_lines_keeps_pages_and_cuts_at_sentences():
    lines = [Line(page=1 + n // 5, text=f"Sentence {n} is here.") for n in range(20)]
    pieces = split_lines(lines, max_chars=100)
    assert all(len(text) <= 100 for text, _, _ in pieces)
    assert pieces[0][1] == 1 and pieces[-1][2] == 4
    assert all(text.endswith(".") for text, _, _ in pieces)


# --- registering -------------------------------------------------------------------------


def test_add_copies_registers_and_recognises_the_same_file(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    pdf = tmp_path / "inbox.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake prospectus")
    kwargs = {"doc_type": "prospectus", "issuer": "iShares", "scope_level": "umbrella",
              "scope_name": "iShares III plc", "doc_date": date(2026, 11, 30), "source": "test"}
    record, new = documents.add(pdf, **kwargs)
    assert new and record.path.startswith("raw/ishares/umbrella_ishares_iii_plc/prospectus_en_")
    assert (tmp_path / record.path).read_bytes() == pdf.read_bytes()
    assert pdf.exists()  # copied, not moved
    again, new_again = documents.add(pdf, **kwargs)
    assert not new_again and again.doc_id == record.doc_id
    assert len(documents.load()) == 1


def test_latest_prospectus_per_umbrella(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    old = parsed().model_copy(update={"doc_id": "old", "doc_date": date(2025, 1, 1)})
    new = parsed()
    documents.save_parsed(old)
    documents.save_parsed(new)
    assert [d.doc_id for d in documents.latest_prospectuses()] == ["p1"]
    assert (tmp_path / "prospectus" / "p1.md").exists()


# --- your real prospectus ----------------------------------------------------------------

REAL = documents.prospectus_dir().exists() and any(documents.prospectus_dir().glob("*.json"))


@pytest.mark.skipif(not REAL, reason="run `fundrag add-prospectus` first")
def test_real_prospectus_describes_all_your_funds_in_its_umbrella():
    if not F.funds_path().exists():
        pytest.skip("run `fundrag funds` first")
    table = F.Funds.load()
    for doc in documents.latest_prospectuses():
        ours = {r.fund for r in table.rows if r.umbrella == doc.umbrella}
        assert ours <= set(doc.funds_described())
