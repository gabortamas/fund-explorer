"""Tests for step 5 (bench/questions.py, bench/scoring.py), with a fake Claude."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace as NS

import pytest

from fundrag import config
from fundrag.bench import questions as bq
from fundrag.bench.questions import Expected, Question
from fundrag.bench.scoring import (
    JUDGE_MODEL,
    check_answer,
    found_at,
    judge_declined,
    mentions,
    sample,
    score_answers,
    score_search,
    summarise_search,
)
from fundrag.index.base import Hit
from fundrag.index.chunk import Chunk
from fundrag.index.dedupe import merge_duplicates
from fundrag.rag.answer import Answer


def exp(value, check, field="f") -> Expected:
    return Expected(isin="IE0000000001", field=field, value=value, check=check)


# --- finding the expected value in an answer -----------------------------------------


@pytest.mark.parametrize("text", ["costs are 0.07% a year", "0.07 % per year"])
def test_percent_found(text):
    assert mentions(text, exp(0.07, "pct"))


def test_percent_not_confused_with_longer_numbers():
    assert not mentions("costs are 10.07%", exp(0.07, "pct"))
    assert mentions("0.20% per year", exp(0.2, "pct"))  # 0.2 written with two decimals


@pytest.mark.parametrize("text", ["7,490 USD", "USD 7490", "7 490 EUR", "7.490 EUR"])
def test_amount_found_with_any_thousands_separator(text):
    assert mentions(text, exp(7490.0, "amount"))


def test_amount_not_found_inside_another_number():
    assert not mentions("17,490 USD", exp(7490.0, "amount"))


@pytest.mark.parametrize("text", ["4 out of 7", "risk class 4", "a 4/7 rating", "class of 4"])
def test_risk_class_found(text):
    assert mentions(text, exp(4, "sri"))


def test_risk_class_needs_its_context():
    assert not mentions("over 4 years", exp(4, "sri"))


def test_years_distribution_and_text():
    assert mentions("hold it for 5 years", exp(5.0, "years"))
    assert mentions("It reinvests income.", exp("accumulating", "distribution"))
    assert not mentions("It pays out income.", exp("accumulating", "distribution"))
    assert mentions("It tracks the MSCI World index.", exp("MSCI World Index", "text"))


# --- generating questions ------------------------------------------------------------

FIELDS = {
    "IE00B5BMR087": {"sri": 4.0, "ongoing_costs_pct": 0.07, "rhp_years": 5.0},
    "IE00B4L5Y983": {"sri": 4.0, "ongoing_costs_pct": 0.2},
}
NAMES = {"IE00B5BMR087": "Core S&P 500", "IE00B4L5Y983": "Core MSCI World"}


def test_generate_makes_every_kind():
    questions = {q.id: q for q in bq.generate(FIELDS, NAMES)}
    single = questions["ongoing_costs_pct:IE00B5BMR087"]
    assert single.kind == "single" and "Core S&P 500" in single.text
    assert single.expected[0].value == 0.07
    assert single.gold == [[("IE00B5BMR087", "composition_of_costs")]]
    assert "rhp_years:IE00B4L5Y983" not in questions  # value missing: no question
    compare = questions["compare_sri:IE00B5BMR087:IE00B4L5Y983"]
    assert len(compare.gold) == 2 and len(compare.expected) == 2
    assert questions["general:lose_money"].gold[0][0] == ("*", "risk_indicator")
    assert questions["fund_size:IE00B4L5Y983"].should_decline
    assert "fund_size:IE00B53SZB19" not in questions  # fund not in this corpus


def test_save_and_load(tmp_path):
    questions = bq.generate(FIELDS, NAMES)
    path = bq.save(questions, tmp_path / "q.jsonl")
    assert bq.load(path) == questions


# --- scoring search ------------------------------------------------------------------


def chunk(isin: str, key: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{isin}:{key}:0", doc_id=isin, doc_type="priips_kid", issuer="T",
        isins=[isin], fund_name=isin, doc_date=None, section_key=key, section_path=[key],
        page_start=1, page_end=1, piece=0, header="", text=text,
    )  # fmt: skip


A, B = "IE0000000001", "IE0000000002"
CORPUS = [chunk(A, "product", "a"), chunk(A, "risk", "same"), chunk(B, "risk", "same"),
          chunk(B, "costs", "b")]  # fmt: skip


def passages(*chunks):
    hits = [Hit(rank=r, score=0, chunk=c) for r, c in enumerate(chunks, 1)]
    return merge_duplicates(hits, corpus=CORPUS)


def test_found_at_returns_rank_of_passage():
    assert found_at(passages(CORPUS[0], CORPUS[3]), [[(B, "costs")]]) == 2
    assert found_at(passages(CORPUS[0]), [[(B, "costs")]]) is None


def test_found_at_counts_merged_copies():
    # Only fund A's risk chunk was returned, but the text is identical in fund B's KID.
    assert found_at(passages(CORPUS[1]), [[(B, "risk")]]) == 1


def test_comparison_needs_every_group():
    p = passages(CORPUS[0], CORPUS[3])
    assert found_at(p, [[(A, "product")], [(B, "costs")]]) == 2
    assert found_at(p, [[(A, "product")], [(B, "risk")]]) is None
    assert found_at(p, [[("*", "costs")]]) == 2  # any fund


def test_score_and_summarise_search():
    class Fixed:
        def search(self, query, k=5, filters=None):
            return [Hit(rank=1, score=1, chunk=CORPUS[3])]

    qs = [Question(id="q1", kind="single", template="t", text="x", gold=[[(B, "costs")]]),
          Question(id="q2", kind="single", template="t", text="y", gold=[[(A, "product")]]),
          Question(id="q3", kind="unanswerable", template="u", text="z", should_decline=True)]
    results = score_search(qs, {"keyword": Fixed()}, CORPUS)
    assert [r.rank for r in results] == [1, None]  # q3 has nothing to find
    n, hit, mrr = summarise_search(results)[("keyword", "single")]
    assert (n, hit, mrr) == (2, 0.5, 0.5)


# --- scoring answers -----------------------------------------------------------------


def answer(text: str) -> Answer:
    return Answer(question="q", text=text, passages=passages(CORPUS[3]), method="hybrid",
                  asked_at=datetime.now(UTC))  # fmt: skip


def test_single_answer_needs_value_and_valid_citation():
    q = Question(id="q", kind="single", template="t", text="q",
                 expected=[exp(0.07, "pct")])  # fmt: skip
    assert check_answer(q, answer("It costs 0.07% [1]."), None).correct
    assert not check_answer(q, answer("It costs 0.07%."), None).correct  # no citation
    assert not check_answer(q, answer("It costs 0.07% [4]."), None).correct  # invented [4]
    assert not check_answer(q, answer("It costs 0.2% [1]."), None).correct  # wrong value


def test_unanswerable_must_decline_and_general_must_answer():
    unans = Question(id="u", kind="unanswerable", template="u", text="q", should_decline=True)
    assert check_answer(unans, answer("The KID does not say."), declined=True).correct
    assert not check_answer(unans, answer("It returned 12% [1]."), declined=False).correct
    general = Question(id="g", kind="general", template="g", text="q")
    assert check_answer(general, answer("Yes [1]."), declined=False).correct
    assert not check_answer(general, answer("Not in the documents."), declined=True).correct


def test_an_answer_cut_off_at_the_limit_is_never_correct():
    q = Question(id="q", kind="single", template="t", text="q",
                 expected=[exp(0.07, "pct")])  # fmt: skip
    a = answer("It costs 0.07% [1]. The fund al")
    a.stop_reason = "max_tokens"
    result = check_answer(q, a, None)
    assert result.values_found and result.cut_off and not result.correct


def test_judge_gives_yes_no_or_unclear():
    for verdict, expected in (("DECLINED", True), ("Answered.", False), ("Hm", None)):
        assert judge_declined("q", "a", FakeClaude("", verdict)) is expected


class FakeClaude:
    """Answers every RAG call with a fixed text; the judge (another model) with a verdict."""

    def __init__(self, reply: str, verdict: str):
        self.reply, self.verdict, self.calls = reply, verdict, []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        text = self.verdict if kwargs["model"] == JUDGE_MODEL else self.reply
        return NS(content=[NS(type="text", text=text)],
                  usage=NS(input_tokens=100, output_tokens=10), stop_reason="end_turn")  # fmt: skip


def test_score_answers_calls_the_judge_only_where_needed():
    class Fixed:
        def search(self, query, k=5, filters=None):
            return [Hit(rank=1, score=1, chunk=CORPUS[3])]

    qs = [Question(id="s", kind="single", template="t", text="q",
                   expected=[exp(0.07, "pct")]),
          Question(id="u", kind="unanswerable", template="u", text="q", should_decline=True)]
    claude = FakeClaude("Costs are 0.07% [1].", "DECLINED")
    results = score_answers(qs, Fixed(), CORPUS, "hybrid", client=claude)
    assert [r.correct for r in results] == [True, True]
    assert [c["model"] for c in claude.calls].count(JUDGE_MODEL) == 1  # one judge call


def test_sample_is_balanced_and_repeatable():
    questions = bq.generate(FIELDS, NAMES)
    first, second = sample(questions, 10), sample(questions, 10)
    assert [q.id for q in first] == [q.id for q in second]
    kinds = {q.kind for q in first}
    assert {"general", "unanswerable", "comparison", "single"} <= kinds


# --- your real data --------------------------------------------------------------------

REAL = (config.PROCESSED_DIR / "fields" / "rules.csv").exists()


@pytest.mark.skipif(not REAL, reason="run `fundrag extract` first")
def test_real_fields_give_218_questions():
    from fundrag.cli import _test_funds
    from fundrag.index.chunk import chunks_path, load_chunks

    if not chunks_path().exists():
        pytest.skip("run `fundrag chunk` first")
    names: dict[str, str] = {}
    for c in load_chunks():
        if c.scope == "share_class":
            names.setdefault(c.isins[0], c.fund_name)
    only = _test_funds()  # the questions stay with the funds they were written for
    fields = {i: v for i, v in bq.load_fields().items() if i in only}
    assert len(bq.generate(fields, names)) == 218
