"""Tests for 4d: merging duplicates (index/dedupe.py) and answering (rag/answer.py).

As in test_agent.py, a fake Claude replays a prepared answer and records what it was
sent, so we test our side (which passages, numbered how, what is saved) for free.
"""

from __future__ import annotations

import json
from types import SimpleNamespace as NS

from fundrag.funds import Funds, ShareClass
from fundrag.index.base import Filters, Hit
from fundrag.index.chunk import Chunk
from fundrag.index.dedupe import merge_duplicates
from fundrag.index.fundmatch import FundMatcher
from fundrag.rag.answer import SYSTEM_PROMPT, ask, format_passages, save_answer


def make_chunk(isin: str, key: str, text: str, page: int = 2) -> Chunk:
    return Chunk(
        chunk_id=f"{isin}:{key}:0", doc_id=isin, doc_type="priips_kid", issuer="Test",
        isins=[isin], fund_name=f"Fund {isin[-2:]}", doc_date=None, section_key=key,
        section_path=["Risks", key], page_start=page, page_end=page, piece=0,
        header="", text=text,
    )  # fmt: skip


LOSE = "You could lose some or all of your investment."
CHUNKS = [
    make_chunk("IE0000000001", "risk", LOSE),
    make_chunk("IE0000000002", "risk", "You could lose some or all\nof your investment."),
    make_chunk("IE0000000003", "risk", LOSE),
    make_chunk("IE0000000001", "investor", "Investors must be able to bear losses."),
    make_chunk("IE0000000004", "risk", "You could lose some or all of your money."),
]


def as_hits(chunks: list[Chunk]) -> list[Hit]:
    return [Hit(rank=r, score=1.0 / r, chunk=c) for r, c in enumerate(chunks, 1)]


class FixedRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = []

    def search(self, query, k=5, filters=None):
        self.calls.append((query, k, filters))
        return as_hits([c for c in self.chunks if not filters or filters.allows(c)])[:k]


class FakeClaude:
    def __init__(self, reply: str, stop_reason: str = "end_turn"):
        self.reply = reply
        self.stop_reason = stop_reason
        self.sent = None
        self.messages = self

    def create(self, **kwargs):
        self.sent = kwargs
        return NS(content=[NS(type="text", text=self.reply)],
                  usage=NS(input_tokens=900, output_tokens=120), stop_reason=self.stop_reason)  # fmt: skip


# --- merging duplicates ----------------------------------------------------------------


def test_identical_texts_become_one_passage_with_all_funds():
    passages = merge_duplicates(as_hits(CHUNKS))
    assert [p.n for p in passages] == [1, 2, 3]
    assert passages[0].isins == ["IE0000000001", "IE0000000002", "IE0000000003"]
    assert passages[0].source == "identical text in the KIDs of 3 funds, p. 2"


def test_texts_differing_in_one_word_stay_apart():
    passages = merge_duplicates(as_hits(CHUNKS))
    assert passages[2].isins == ["IE0000000004"]  # "money" instead of "investment"
    assert passages[2].source.startswith("Fund 04: KID IE0000000004")


def test_passage_collects_identical_copies_the_search_missed():
    only_one_copy = as_hits([CHUNKS[3]])
    twin = make_chunk("IE0000000009", "investor", "Investors must be able to bear losses.")
    passages = merge_duplicates(only_one_copy, corpus=CHUNKS + [twin])
    assert passages[0].isins == ["IE0000000001", "IE0000000009"]


def test_fund_filter_also_limits_the_copies():
    twin = make_chunk("IE0000000009", "investor", "Investors must be able to bear losses.")
    retriever = FixedRetriever(CHUNKS + [twin])
    answer = ask("q", retriever, client=FakeClaude("[1]"), corpus=CHUNKS + [twin],
                 filters=Filters(isins=["IE0000000001"]))  # fmt: skip
    assert all(p.isins == ["IE0000000001"] for p in answer.passages)


def test_merging_keeps_order_and_limits_to_k():
    passages = merge_duplicates(as_hits(CHUNKS), k=2)
    assert [p.chunks[0].section_key for p in passages] == ["risk", "investor"]


# --- answering --------------------------------------------------------------------------


def test_claude_gets_numbered_passages_and_the_rules():
    claude = FakeClaude("Yes, you could lose all of it [1]. Investors must bear losses [2].")
    answer = ask("Can I lose all my money?", FixedRetriever(CHUNKS), client=claude, k=3)
    sent = claude.sent
    assert sent["system"] == SYSTEM_PROMPT
    assert "Inform, never advise" in sent["system"]
    user = sent["messages"][0]["content"]
    assert user.endswith("Question: Can I lose all my money?")
    assert '<passage n="1">' in user and '<passage n="3">' in user
    assert "Fund 01 (IE0000000001); Fund 02 (IE0000000002); Fund 03 (IE0000000003)" in user
    assert answer.cited == [1, 2]
    assert answer.unknown_citations == []
    assert (answer.input_tokens, answer.output_tokens) == (900, 120)


def test_answer_reads_citations_in_any_bracket_form():
    claude = FakeClaude("Costs are low [1, 3] and risk is high [2][7].")
    answer = ask("q", FixedRetriever(CHUNKS), client=claude, k=3)
    assert answer.cited == [1, 3, 2, 7]
    assert answer.unknown_citations == [7]  # only 3 passages exist


def test_fund_filter_is_passed_to_the_search():
    retriever = FixedRetriever(CHUNKS)
    claude = FakeClaude("[1]")
    answer = ask("q", retriever, client=claude, filters=Filters(isins=["IE0000000004"]))
    assert retriever.calls[0][2].isins == ["IE0000000004"]
    assert [p.isins for p in answer.passages] == [["IE0000000004"]]


def test_no_passages_means_no_claude_call():
    claude = FakeClaude("should not be used")
    answer = ask("helicopter?", FixedRetriever([]), client=claude)
    assert claude.sent is None and answer.model is None
    assert "cannot answer" in answer.text


def test_answer_that_hits_the_limit_is_marked(tmp_path):
    claude = FakeClaude("Yes [1]. The rea", stop_reason="max_tokens")
    answer = ask("q", FixedRetriever(CHUNKS), client=claude)
    assert answer.cut_off
    assert json.loads(save_answer(answer, tmp_path).read_text(encoding="utf-8"))["cut_off"]
    assert not ask("q", FixedRetriever(CHUNKS), client=FakeClaude("Yes [1].")).cut_off


def test_claude_is_told_when_a_name_fits_two_funds():
    rows = [ShareClass(isin=f"IE000000000{n}", share_class=c, fund=f"{core}Big World UCITS ETF",
                       umbrella="U", issuer="T", source_doc_id=str(n))
            for n, core, c in ((1, "Core ", "Accu"), (2, "", "Dist"))]  # fmt: skip
    claude = FakeClaude("Two funds fit [1].")
    answer = ask("Can I lose money with Big World?", FixedRetriever(CHUNKS), client=claude,
                 corpus=CHUNKS, matcher=FundMatcher(Funds(rows)))  # fmt: skip
    user = claude.sent["messages"][0]["content"]
    assert 'Note: "Big World" can mean 2 funds' in user
    assert user.endswith("Question: Can I lose money with Big World?")  # as the person wrote it
    assert answer.query == "Can I lose money with ?"
    assert answer.passages[0].isins == ["IE0000000001", "IE0000000002"]


def test_saved_record_has_question_passages_and_citations(tmp_path):
    answer = ask("Can I lose?", FixedRetriever(CHUNKS), client=FakeClaude("Yes [1]."), k=2)
    record = json.loads(save_answer(answer, tmp_path).read_text(encoding="utf-8"))
    assert record["question"] == "Can I lose?" and record["cited"] == [1]
    assert record["passages"][0]["source"] == "identical text in the KIDs of 3 funds, p. 2"
    assert len(record["passages"][0]["chunks"]) == 3


def test_format_passages_shows_section_and_source():
    text = format_passages(merge_duplicates(as_hits(CHUNKS[3:4])))
    assert "Section: Risks > investor" in text
    assert "Source: Fund 01: KID IE0000000001 (undated), p. 2" in text
