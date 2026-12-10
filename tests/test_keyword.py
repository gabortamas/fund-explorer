"""Tests for keyword search (index/keyword.py): tokenizer, BM25 behaviour, filters."""

from __future__ import annotations

import pytest

from fundrag.index.base import Filters
from fundrag.index.chunk import Chunk, chunks_path, load_chunks
from fundrag.index.keyword import KeywordIndex, tokenize


def make_chunk(n: int, text: str, isin: str = "IE0000000001", key: str = "costs") -> Chunk:
    return Chunk(
        chunk_id=f"doc{n}:{key}:0", doc_id=f"doc{n}", doc_type="priips_kid", issuer="Test",
        isins=[isin], fund_name=f"Fund {n}", doc_date=None, section_key=key,
        section_path=[key], page_start=1, page_end=1, piece=0,
        header=f"Fund: Fund {n} (ISIN {isin})", text=text,
    )  # fmt: skip


# --- tokenizer -----------------------------------------------------------------------


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("What are THE ongoing costs?") == ["ongoing", "cost"]


def test_tokenize_keeps_numbers_and_isins_whole():
    assert tokenize("0.20% of 10,000 USD, ISIN IE00B4L5Y983") == [
        "0.20", "10,000", "usd", "isin", "ie00b4l5y983",
    ]  # fmt: skip


def test_tokenize_folds_plurals_but_not_everything_ending_in_s():
    assert tokenize("fees risks policies class ucits bonus") == [
        "fee", "risk", "policy", "class", "ucit", "bonus",
    ]  # fmt: skip


# --- BM25 ----------------------------------------------------------------------------


def test_rare_word_beats_common_word():
    chunks = [make_chunk(i, "the fund has costs") for i in range(9)]
    chunks.append(make_chunk(9, "the fund has costs and a securities lending programme"))
    hits = KeywordIndex(chunks).search("costs securities lending")
    assert hits[0].chunk.chunk_id == "doc9:costs:0"  # only it has the rare words


def test_word_in_every_chunk_counts_little():
    chunks = [make_chunk(i, f"costs word{i}") for i in range(10)]
    index = KeywordIndex(chunks)
    common = index.explain("costs", "doc0:costs:0")["cost"]
    rare = index.explain("word0", "doc0:costs:0")["word0"]
    assert common < rare / 5


def test_long_chunk_is_penalised_for_its_length():
    short = make_chunk(1, "ongoing costs")
    long_ = make_chunk(2, "ongoing costs " + "filler " * 200)
    hits = KeywordIndex([long_, short]).search("ongoing costs")
    assert hits[0].chunk.chunk_id == "doc1:costs:0"


def test_no_match_returns_nothing():
    assert KeywordIndex([make_chunk(1, "costs")]).search("helicopter") == []


def test_filters_restrict_before_ranking():
    chunks = [
        make_chunk(1, "ongoing costs", isin="IE0000000001"),
        make_chunk(2, "ongoing costs ongoing costs", isin="IE0000000002"),
        make_chunk(3, "ongoing costs", isin="IE0000000001", key="risk"),
    ]
    index = KeywordIndex(chunks)
    only_fund_1 = index.search("ongoing costs", filters=Filters(isins=["IE0000000001"]))
    assert {i for h in only_fund_1 for i in h.chunk.isins} == {"IE0000000001"}
    only_costs = index.search(
        "ongoing costs", filters=Filters(isins=["IE0000000001"], section_keys=["costs"])
    )
    assert [h.chunk.chunk_id for h in only_costs] == ["doc1:costs:0"]


def test_ranks_are_numbered_from_one_and_k_is_respected():
    hits = KeywordIndex([make_chunk(i, "costs") for i in range(10)]).search("costs", k=3)
    assert [h.rank for h in hits] == [1, 2, 3]


# --- your real chunks ----------------------------------------------------------------

REAL = chunks_path().exists()


@pytest.mark.skipif(not REAL, reason="run `fundrag chunk` first")
def test_real_isin_question_finds_that_funds_costs():
    index = KeywordIndex(load_chunks())
    top = index.search("IE00B4L5Y983 transaction costs", k=1)[0].chunk
    assert (top.isins, top.section_key) == (["IE00B4L5Y983"], "composition_of_costs")


@pytest.mark.skipif(not REAL, reason="run `fundrag chunk` first")
def test_real_fund_filter_finds_the_right_section():
    index = KeywordIndex(load_chunks())
    hits = index.search("performance scenarios", k=1, filters=Filters(isins=["IE00BF4RFH31"]))
    assert hits[0].chunk.section_key == "performance_scenarios"
