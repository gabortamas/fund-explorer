"""The hard test set: 44 realistic questions, and how their answers are scored.

The first test set (bench/questions.py) is made from templates: full fund names, one fact
each. With 40 of 40 correct it can no longer show whether a change helps. The questions
here (data/eval/hard_questions.toml) were written from the documents to be difficult:

    two_sections    the answer stands in two places of the KID
    all_funds       about all 24 funds at once ("Which are the cheapest?")
    vague_names     fund names as people type them, with typos or several matches
    two_documents   the KID and the prospectus side by side
    prospectus      details that only the prospectus has
    advice          "Should I buy ...?": inform, do not advise
    no_answer       the documents do not contain the answer

**Scoring.** Free text cannot be checked by looking for one number. So each question lists
the *facts* a right answer must state and the *mistakes* that make it wrong, and a second
Claude call (the "judge") ticks them off one by one. That is easier to get right than
"give this answer a mark from 1 to 10", and everyone can see why an answer failed.

An answer is **correct** if it states every fact, makes no listed mistake, cites only
passages that exist and is not cut off. The share of facts stated is reported too: it
gives partial credit, so it reacts to improvements that do not complete an answer yet.

**Who checks the judge?** For every tick it must copy the words of the answer it relied
on, and plain code checks that these words are really there. If they are not, the answer
is marked "look at this one" instead of trusting the tick. The judge is the same model
for every run, so that two models are measured with the same ruler.

**Held-out questions.** 20 of the 44 are marked `held_out`: the program prints only their
total. While we improve the assistant we look at the other 24. If the score rises there
but not on the held-out ones, we have tuned it to the questions, not made it better.
(The same idea as a test set in machine learning.)

`source_coverage` needs no Claude call: it checks whether the search hands over the
passages in which the facts stand.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections import defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from math import comb
from pathlib import Path

import anthropic
from pydantic import BaseModel, ConfigDict

from fundrag import config
from fundrag.index.base import Retriever
from fundrag.index.chunk import Chunk
from fundrag.index.dedupe import Passage
from fundrag.index.fundmatch import FundMatcher
from fundrag.rag.answer import Answer, ask

JUDGE_MODEL = "claude-sonnet-5-6"
JUDGE_MAX_TOKENS = 8000  # the judge thinks first, and thinking counts towards this
KINDS = ["two_sections", "all_funds", "vague_names", "two_documents", "prospectus",
         "advice", "no_answer"]  # fmt: skip


class HardQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelt key in the file is an error

    id: str
    kind: str
    held_out: bool
    text: str
    facts: list[str]
    wrong: list[str] = []
    sources: list[tuple[str, str]] = []  # (ISIN or "prospectus", exact words)
    table: str | None = None  # all_funds: the rule applied to the fields table


def questions_path() -> Path:
    return config.DATA_DIR / "eval" / "hard_questions.toml"


def load(path: Path | None = None) -> list[HardQuestion]:
    with (path or questions_path()).open("rb") as fh:
        return [HardQuestion.model_validate(q) for q in tomllib.load(fh)["question"]]


# --- does the search hand over the right passages? (free) ----------------------------------


def _squeeze(text: str) -> str:
    return " ".join(text.split())


def in_chunk(source: tuple[str, str], chunk: Chunk) -> bool:
    document, words = source
    if document == "prospectus":
        right_document = chunk.doc_type == "prospectus"
    else:
        right_document = chunk.doc_type == "priips_kid" and document in chunk.isins
    return right_document and _squeeze(words) in _squeeze(chunk.text)


def source_coverage(q: HardQuestion, passages: list[Passage]) -> float | None:
    """Share of the question's sources that are among the passages (None: it has none)."""
    if not q.sources:
        return None
    chunks = [c for p in passages for c in p.chunks]
    return sum(any(in_chunk(s, c) for c in chunks) for s in q.sources) / len(q.sources)


# --- the judge -----------------------------------------------------------------------------

JUDGE_PROMPT = """\
You check an answer about investment funds against an answer key. Do not judge style, \
length or whether you agree with the key. Only decide, for each numbered statement, \
whether it holds for the answer.

FACTS: a fact is "stated" if the answer says it, in any wording. Numbers must agree \
(0.2% is the same as 0.20%). It is not stated if the answer says it does not know, or \
leaves it out, or says something different.

MISTAKES: a mistake is "made" if the answer really does what is described. If in doubt, \
it is not made.

For every fact that is stated and every mistake that is made, copy the shortest passage \
of the answer that shows it, word for word. Otherwise leave the quote empty.

Reply with JSON only, in this form:
{{"facts": [{{"n": 1, "stated": true, "quote": "..."}}], \
"mistakes": [{{"n": 1, "made": false, "quote": ""}}]}}

<question>
{question}
</question>

<facts>
{facts}
</facts>

<mistakes>
{mistakes}
</mistakes>

<answer>
{answer}
</answer>"""


class Tick(BaseModel):
    text: str  # the fact or the mistake
    holds: bool  # stated / made
    quote: str = ""  # the judge's evidence, copied from the answer
    quote_found: bool = True  # checked by code


class Verdict(BaseModel):
    facts: list[Tick]
    mistakes: list[Tick]


def _words(text: str) -> list[str]:
    text = re.sub(r"\[[\d,\s]+\]", " ", text)  # citations such as [1] or [2, 3]
    return re.findall(r"[a-z0-9€$£%]+(?:[.,]\d+)*", text.lower())


def quote_is_in(quote: str, answer: str) -> bool:
    """Is the quote in the answer? Punctuation, bold marks and citations are ignored, and
    a quote with "..." in the middle is checked part by part."""
    whole = " " + " ".join(_words(answer)) + " "
    parts = [" ".join(_words(part)) for part in re.split(r"\.\.\.|…", quote)]
    parts = [p for p in parts if p]
    return bool(parts) and all(f" {p} " in whole for p in parts)


def _numbered(items: list[str]) -> str:
    return "\n".join(f"{n}. {text}" for n, text in enumerate(items, 1)) or "(none)"


def read_verdict(reply: str, q: HardQuestion, answer: str) -> Verdict | None:
    """The judge's JSON as a Verdict; None if it is unusable or incomplete."""
    start, end = reply.find("{"), reply.rfind("}")
    try:
        data = json.loads(reply[start : end + 1])
        facts = {int(t["n"]): (t["stated"], t.get("quote") or "") for t in data["facts"]}
        made = {int(t["n"]): (t["made"], t.get("quote") or "") for t in data["mistakes"]}
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    if set(facts) != set(range(1, len(q.facts) + 1)):
        return None
    if q.wrong and set(made) != set(range(1, len(q.wrong) + 1)):
        return None

    def ticks(texts: list[str], given: dict) -> list[Tick]:
        out = []
        for n, text in enumerate(texts, 1):
            holds, quote = given[n]
            found = quote_is_in(quote, answer) if holds is True else True
            out.append(Tick(text=text, holds=holds is True, quote=quote, quote_found=found))
        return out

    return Verdict(facts=ticks(q.facts, facts), mistakes=ticks(q.wrong, made))


def judge(q: HardQuestion, answer: str, client, model: str = JUDGE_MODEL) -> Verdict | None:
    """Tick off facts and mistakes; asks a second time if the first reply is unusable."""
    prompt = JUDGE_PROMPT.format(question=q.text, facts=_numbered(q.facts),
                                 mistakes=_numbered(q.wrong), answer=answer)  # fmt: skip
    for _ in range(2):
        response = client.messages.create(
            model=model, max_tokens=JUDGE_MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}],
        )  # fmt: skip
        reply = "".join(b.text for b in response.content if b.type == "text")
        if verdict := read_verdict(reply, q, answer):
            return verdict
    return None


# --- one result per question ---------------------------------------------------------------


class HardResult(BaseModel):
    question_id: str
    kind: str
    held_out: bool
    question: str
    model: str | None
    answer: str
    verdict: Verdict | None  # None: the judge's reply was unusable
    citations_ok: bool
    cut_off: bool
    coverage: float | None  # share of the sources among the passages
    correct: bool
    input_tokens: int
    output_tokens: int
    steps: list[str] = []  # the agent's tool calls, in order; empty for the simple version

    @property
    def fact_share(self) -> float:
        facts = self.verdict.facts if self.verdict else []
        return sum(t.holds for t in facts) / len(facts) if facts else 0.0

    @property
    def look_at(self) -> bool:
        """The judge gave no usable reply, or its evidence is not in the answer."""
        if self.verdict is None:
            return True
        return any(not t.quote_found for t in self.verdict.facts + self.verdict.mistakes)

    def why_wrong(self) -> list[str]:
        out = []
        if self.verdict is None:
            out.append("the judge gave no usable reply")
        else:
            out += [f"missing: {t.text}" for t in self.verdict.facts if not t.holds]
            out += [f"mistake: {t.text}" for t in self.verdict.mistakes if t.holds]
        if not self.citations_ok:
            out.append("cites a passage that does not exist, or nothing at all")
        if self.cut_off:
            out.append("cut off at the length limit")
        return out


def score(q: HardQuestion, a: Answer, verdict: Verdict | None) -> HardResult:
    may_cite_nothing = q.kind in ("no_answer", "advice")
    citations = not a.unknown_citations and (bool(a.cited) or may_cite_nothing)
    right = (verdict is not None and all(t.holds for t in verdict.facts)
             and not any(t.holds for t in verdict.mistakes))  # fmt: skip
    return HardResult(
        question_id=q.id, kind=q.kind, held_out=q.held_out, question=q.text, model=a.model,
        answer=a.text, verdict=verdict, citations_ok=citations, cut_off=a.cut_off,
        coverage=source_coverage(q, a.passages), correct=right and citations and not a.cut_off,
        input_tokens=a.input_tokens, output_tokens=a.output_tokens,
        steps=[s.text for s in getattr(a, "steps", []) if s.kind in ("tool", "error")],
    )  # fmt: skip


def run(
    questions: list[HardQuestion],
    retriever: Retriever,
    corpus: list[Chunk],
    *,
    matcher: FundMatcher,
    model: str,
    client: anthropic.Anthropic | None = None,
    parallel: int = 4,
    answer: Callable[[str], Answer] | None = None,
    on_result: Callable[[HardResult], None] | None = None,
) -> list[HardResult]:
    """Answer and judge every question, a few at a time (most of the time is waiting for
    Claude). Results come back in the order of the questions. `answer` replaces the simple
    version by another way of answering, such as the agent."""
    client = client or anthropic.Anthropic()

    def one(q: HardQuestion) -> HardResult:
        if answer:
            a = answer(q.text)
        else:
            a = ask(q.text, retriever, corpus=corpus, matcher=matcher, client=client, model=model)
        return score(q, a, judge(q, a.text, client))

    results = []
    pool = ThreadPoolExecutor(max_workers=parallel)
    try:
        for result in pool.map(one, questions):
            results.append(result)
            if on_result:
                on_result(result)
    finally:
        # After an error, do not start (and pay for) the questions still waiting.
        pool.shutdown(wait=True, cancel_futures=True)
    return results


# --- comparing two runs --------------------------------------------------------------------


def totals(results: Iterable[HardResult]) -> dict[str, tuple[int, int, float]]:
    """group -> (correct, n, mean share of facts). Groups: each kind, "seen",
    "held out" and "all"."""
    groups: dict[str, list[HardResult]] = defaultdict(list)
    for r in results:
        groups["held out" if r.held_out else "seen"].append(r)
        groups["all"].append(r)
        groups[r.kind].append(r)
    return {g: (sum(r.correct for r in rs), len(rs), sum(r.fact_share for r in rs) / len(rs))
            for g, rs in groups.items()}  # fmt: skip


def mcnemar(a: list[HardResult], b: list[HardResult]) -> tuple[int, int, float]:
    """(only a correct, only b correct, two-sided exact p) on the shared questions."""
    right_b = {r.question_id: r.correct for r in b}
    pairs = [(r.correct, right_b[r.question_id]) for r in a if r.question_id in right_b]
    only_a = sum(x and not y for x, y in pairs)
    only_b = sum(y and not x for x, y in pairs)
    n = only_a + only_b
    if n == 0:
        return 0, 0, 1.0
    tail = sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return only_a, only_b, min(1.0, 2 * tail)


def load_run(path: Path) -> list[HardResult]:
    with path.open(encoding="utf-8") as fh:
        return [HardResult.model_validate_json(line) for line in fh if line.strip()]
