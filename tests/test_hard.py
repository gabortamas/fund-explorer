"""Tests for the hard test set (bench/hard.py), with a fake Claude: scoring, the check of
the judge's evidence, and the answer key itself against your real documents."""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from types import SimpleNamespace as NS

import pytest

from fundrag import config
from fundrag.bench import hard
from fundrag.bench.hard import HardQuestion, HardResult
from fundrag.index.base import Hit
from fundrag.index.chunk import Chunk
from fundrag.index.dedupe import Passage
from fundrag.rag.answer import Answer

ISIN = "IE0000000001"
CHUNK = Chunk(
    chunk_id="c1", doc_id="d", doc_type="priips_kid", issuer="T", isins=[ISIN],
    fund_name="Fund", doc_date=None, section_key="costs", section_path=["costs"],
    page_start=1, page_end=1, piece=0, header="", text="We do not charge\nan exit fee.",
)  # fmt: skip
Q = HardQuestion(id="q", kind="two_sections", held_out=False, text="Can I leave, at what cost?",
                 facts=["You can sell earlier", "No exit fee"], wrong=["Says it is unknown"],
                 sources=[(ISIN, "charge an exit fee."), ("prospectus", "never found")])  # fmt: skip
TEXT = "Yes, you **can sell** earlier [1]. There is no exit fee [1]."


def answer(text: str = TEXT, stop: str = "end_turn") -> Answer:
    return Answer(question="q", text=text, passages=[Passage(n=1, chunks=[CHUNK])],
                  method="hybrid", stop_reason=stop, asked_at=datetime.now(UTC))  # fmt: skip


def reply(stated=(True, True), made=False, quotes=("can sell earlier", "no exit fee")) -> str:
    return json.dumps({
        "facts": [{"n": n, "stated": s, "quote": q if s else ""}
                  for n, (s, q) in enumerate(zip(stated, quotes, strict=True), 1)],
        "mistakes": [{"n": 1, "made": made, "quote": "no exit fee" if made else ""}],
    })  # fmt: skip


def result(text: str = TEXT, stop: str = "end_turn", **kwargs) -> HardResult:
    return hard.score(Q, answer(text, stop), hard.read_verdict(reply(**kwargs), Q, text))


# --- scoring one answer ------------------------------------------------------------------


def test_correct_needs_every_fact_and_no_mistake():
    assert result().correct and result().fact_share == 1.0
    missing = result(stated=(True, False))
    assert not missing.correct and missing.fact_share == 0.5
    assert missing.why_wrong() == ["missing: No exit fee"]
    mistaken = result(made=True)
    assert not mistaken.correct and mistaken.why_wrong() == ["mistake: Says it is unknown"]


def test_cut_off_or_uncited_answers_are_wrong():
    assert not result(stop="max_tokens").correct
    assert not result(text="You can sell earlier. There is no exit fee.").correct
    assert not result(text="You can sell earlier [7]. There is no exit fee.").correct


def test_judges_evidence_must_be_in_the_answer():
    assert not result().look_at
    assert result(quotes=("can sell earlier", "exit costs nothing")).look_at


def test_quote_check_ignores_bold_citations_and_gaps():
    text = "The fee is **0.20%** a year [1], and nothing else [2, 3] is charged."
    assert hard.quote_is_in("the fee is 0.20% a year, and nothing else is charged", text)
    assert hard.quote_is_in("The fee ... nothing else", text)
    assert not hard.quote_is_in("The fee is 0.2% a year", text)
    assert not hard.quote_is_in("", text)


def test_unusable_judge_replies_are_not_guessed():
    assert hard.read_verdict("I think it is fine.", Q, TEXT) is None
    assert hard.read_verdict('{"facts": [], "mistakes": []}', Q, TEXT) is None  # incomplete
    assert hard.read_verdict("```json\n" + reply() + "\n```", Q, TEXT) is not None
    lost = hard.score(Q, answer(), None)
    assert not lost.correct and lost.look_at


def test_source_coverage_counts_what_the_search_handed_over():
    assert hard.source_coverage(Q, [Passage(n=1, chunks=[CHUNK])]) == 0.5  # 1 of 2 sources
    no_sources = Q.model_copy(update={"sources": []})
    assert hard.source_coverage(no_sources, []) is None


# --- a whole run -------------------------------------------------------------------------


class FakeClaude:
    """Answers questions with TEXT; as the judge, first with nonsense, then properly."""

    def __init__(self):
        self.messages, self.models, self.judged = self, [], 0
        self.lock = threading.Lock()

    def create(self, **kwargs):
        with self.lock:
            self.models.append(kwargs["model"])
            text = TEXT
            if kwargs["model"] == hard.JUDGE_MODEL:
                assert "1. You can sell earlier" in kwargs["messages"][0]["content"]
                self.judged += 1
                text = "hm" if self.judged == 1 else reply()
        return NS(content=[NS(type="thinking", thinking=""), NS(type="text", text=text)],
                  usage=NS(input_tokens=10, output_tokens=5), stop_reason="end_turn")  # fmt: skip


class Fixed:
    def search(self, query, k=5, filters=None):
        return [Hit(rank=1, score=1, chunk=CHUNK)]


def test_run_asks_judges_and_keeps_the_order():
    questions = [Q.model_copy(update={"id": f"q{n}"}) for n in range(5)]
    claude, seen = FakeClaude(), []
    results = hard.run(questions, Fixed(), [CHUNK], matcher=None, model="some-model",
                       client=claude, parallel=2, on_result=seen.append)  # fmt: skip
    assert [r.question_id for r in results] == ["q0", "q1", "q2", "q3", "q4"] and seen == results
    assert all(r.correct for r in results)
    assert claude.models.count("some-model") == 5
    assert claude.judged == 6  # one judge call repeated


def test_run_can_be_saved_and_loaded(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text(result().model_dump_json() + "\n", encoding="utf-8")
    assert hard.load_run(path) == [result()]


# --- comparing runs ----------------------------------------------------------------------


def runs(*corrects):
    return [result().model_copy(update={"question_id": str(n), "correct": c})
            for n, c in enumerate(corrects)]  # fmt: skip


def test_mcnemar_uses_only_the_questions_that_differ():
    a = runs(True, True, False, False, False, False, False, False)
    b = runs(True, False, True, True, True, True, True, True)
    only_a, only_b, p = hard.mcnemar(a, b)
    assert (only_a, only_b) == (1, 6) and p == pytest.approx(2 * (1 + 7) / 2**7)
    assert hard.mcnemar(a, a) == (0, 0, 1.0)


def test_totals_separate_seen_and_held_out():
    results = runs(True, False)
    results[1].held_out = True
    t = hard.totals(results)
    assert t["seen"][:2] == (1, 1) and t["held out"][:2] == (0, 1) and t["all"][:2] == (1, 2)


# --- the answer key against your real documents --------------------------------------------


def test_the_question_file_is_sound():
    questions = hard.load()
    assert len(questions) == 44 == len({q.id for q in questions})
    assert sum(q.held_out for q in questions) == 20
    assert {q.kind for q in questions} == set(hard.KINDS)
    assert all(q.facts for q in questions)
    assert all(q.sources or q.table or q.kind == "no_answer" for q in questions)


CHUNKS = config.PROCESSED_DIR / "chunks" / "chunks.jsonl"
FIELDS = config.PROCESSED_DIR / "fields" / "rules.csv"


@pytest.mark.skipif(not CHUNKS.exists(), reason="run `fundrag chunk` first")
def test_every_source_quote_is_in_the_documents():
    from fundrag.index.chunk import load_chunks

    chunks = load_chunks()
    if not any(c.doc_type == "prospectus" for c in chunks):
        pytest.skip("run `fundrag add-prospectus` first")
    missing = [(q.id, s) for q in hard.load() for s in q.sources
               if not any(hard.in_chunk(s, c) for c in chunks)]  # fmt: skip
    assert missing == []


@pytest.mark.skipif(not FIELDS.exists(), reason="run `fundrag extract` first")
def test_answers_about_all_funds_match_the_fields_table():
    from fundrag.bench.questions import load_fields
    from fundrag.cli import _test_funds
    from fundrag.funds import Funds

    only = _test_funds()
    fields = {i: f for i, f in load_fields().items() if i in only}
    names = {r.isin: r.fund for r in Funds.load().only(only).rows}
    for q in hard.load():
        if not q.table:
            continue
        field, op, target = q.table.split()
        values = {isin: f[field] for isin, f in fields.items()}
        if target in ("max", "min"):
            target = {"max": max, "min": min}[target](values.values())
        elif target.replace(".", "").isdigit():
            target = float(target)
        chosen = {i for i, v in values.items() if (v <= target if op == "<=" else v == target)}
        if q.id == "all_distributing":
            assert q.facts == [f"{len(chosen)} funds pay out their income"]
            continue
        stated = {i for i, name in names.items()
                  if any(name.split(" UCITS")[0] + end in f + " " for f in q.facts
                         for end in (" ", ":"))}  # fmt: skip
        assert stated == chosen, q.id
