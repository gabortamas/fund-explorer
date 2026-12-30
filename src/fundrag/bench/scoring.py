"""Score search and answers on the generated test questions (bench/questions.py).

Search (free, runs on the laptop, all three methods):
  For each question: the passages the RAG pipeline would give Claude (rag/retrieve.py;
  `select` can swap in the older, plain way for comparison). A question counts as
  **found** if every gold group (fund + section) appears among them; its **rank** is the
  position of the passage that completes the last group. Reported per method and per
  question kind: the share found ("hit rate") and the mean reciprocal rank (MRR:
  the average of 1/rank, 0 when not found; 1.0 means always first).

Answers (costs one Claude call per question, plus a tiny judge call where needed):
  For a sample of questions, `fundrag ask` is run and the answer checked:
  - single / comparison: every expected value appears in the answer (numbers found by
    pattern, e.g. 0.07 % as "0.07%", 7490 as "7,490"), and the citations are valid;
  - general: the answer answers (not declines) and cites valid passages;
  - unanswerable: the answer declines, i.e. says the documents do not contain it;
  - always: the answer is complete. One that hit the length limit is wrong, whatever it
    contains (until 26 December such answers could count as correct).
  Whether an answer answers or declines is judged by a small, cheap model (Haiku) with
  a one-word reply. Everything else is checked by plain code.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from collections.abc import Callable

import anthropic
from pydantic import BaseModel

from fundrag.bench.questions import Expected, Question
from fundrag.index.base import Retriever
from fundrag.index.chunk import Chunk
from fundrag.index.dedupe import Passage
from fundrag.index.fundmatch import FundMatcher
from fundrag.rag.answer import Answer, ask
from fundrag.rag.retrieve import Retrieved, retrieve

JUDGE_MODEL = "claude-haiku-5-5"
JUDGE_MAX_TOKENS = 500  # one word is enough, but a model that thinks first needs room

# --- does the answer contain the expected value? ---------------------------------------


def _plain_numbers(text: str) -> str:
    """'7,490' / '7 490' / '7.490 EUR' -> '7490' (thousands separators removed)."""
    return re.sub(r"(?<=\d)[,   .](?=\d{3}(?!\d))", "", text)


def mentions(answer: str, expected: Expected) -> bool:
    v = expected.value
    if expected.check == "pct":
        forms = {f"{v:g}", f"{v:.2f}", f"{v:.1f}"}
        return any(re.search(rf"(?<![\d.]){re.escape(f)}\s*%", answer) for f in forms)
    if expected.check == "amount":
        whole = f"{v:.0f}"
        return re.search(rf"(?<![\d.]){whole}(?:\.0+)?(?![\d])", _plain_numbers(answer)) is not None
    if expected.check == "sri":
        n = int(v)
        return re.search(rf"\b{n}\s*(?:out of|/|of)\s*7\b|\b(?:class|category|level|rating)"
                         rf"\s*(?:of\s*)?{n}\b", answer, re.IGNORECASE) is not None  # fmt: skip
    if expected.check == "years":
        return re.search(rf"\b{v:g}\s*years?\b", answer, re.IGNORECASE) is not None
    if expected.check == "distribution":
        pattern = r"distribut|pays? out|paid out" if v == "distributing" else r"accumulat|reinvest"
        return re.search(pattern, answer, re.IGNORECASE) is not None
    # text, e.g. a benchmark: its core name, without "Index" and what follows
    core = re.split(r"\s+Index\b", str(v))[0].strip().lower()
    return core in answer.lower()


# --- search -------------------------------------------------------------------------------


def _matches(chunk: Chunk, isin: str, section: str) -> bool:
    return (isin == "*" or isin in chunk.isins) and chunk.section_key == section


def found_at(passages: list[Passage], gold: list[list[tuple[str, str]]]) -> int | None:
    """Rank at which all gold groups are covered, or None if some group is missing."""
    worst = 0
    for group in gold:
        ranks = [p.n for p in passages
                 if any(_matches(c, i, s) for c in p.chunks for i, s in group)]  # fmt: skip
        if not ranks:
            return None
        worst = max(worst, min(ranks))
    return worst


class SearchResult(BaseModel):
    question_id: str
    kind: str
    method: str
    rank: int | None


def score_search(
    questions: list[Question],
    retrievers: dict[str, Retriever],
    corpus: list[Chunk],
    select: Callable[..., Retrieved] = retrieve,
) -> list[SearchResult]:
    """`select(question, retriever, corpus)` returns the passages Claude would get."""
    results = []
    for q in questions:
        if not q.gold:
            continue  # unanswerable: nothing to find
        for method, retriever in retrievers.items():
            passages = select(q.text, retriever, corpus).passages
            results.append(SearchResult(question_id=q.id, kind=q.kind, method=method,
                                        rank=found_at(passages, q.gold)))  # fmt: skip
    return results


def summarise_search(
    results: list[SearchResult],
) -> dict[tuple[str, str], tuple[int, float, float]]:
    """(method, kind) -> (n, hit rate, MRR); kind "all" covers every question."""
    groups: dict[tuple[str, str], list[int | None]] = defaultdict(list)
    for r in results:
        groups[(r.method, r.kind)].append(r.rank)
        groups[(r.method, "all")].append(r.rank)
    return {
        key: (len(ranks), sum(r is not None for r in ranks) / len(ranks),
              sum(1 / r for r in ranks if r) / len(ranks))
        for key, ranks in groups.items()
    }  # fmt: skip


# --- answers ------------------------------------------------------------------------------

JUDGE_PROMPT = """\
Below is a question and an answer written from document excerpts. Does the answer give \
an answer to the question (ANSWERED), or does it say that the documents do not contain \
the information (DECLINED)? If it gives a partial answer and says the rest is missing, \
reply ANSWERED. Reply with exactly one word: ANSWERED or DECLINED.

Question: {question}

Answer:
{answer}"""


def judge_declined(question: str, answer: str, client, model: str = JUDGE_MODEL) -> bool | None:
    """True = declined, False = answered, None = the judge gave neither word."""
    response = client.messages.create(
        model=model, max_tokens=JUDGE_MAX_TOKENS,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(question=question,
                                                                   answer=answer)}],
    )  # fmt: skip
    word = "".join(b.text for b in response.content if b.type == "text").strip().upper()
    return {"DECLINED": True, "ANSWERED": False}.get(word.rstrip("."))


class AnswerResult(BaseModel):
    question_id: str
    kind: str
    question: str
    answer: str
    values_found: bool | None  # all expected values present (None: nothing expected)
    citations_ok: bool  # cites at least one passage when answering, and none invented
    declined: bool | None  # judged; None when not judged
    cut_off: bool = False  # hit the length limit
    correct: bool
    input_tokens: int
    output_tokens: int


def check_answer(q: Question, a: Answer, declined: bool | None) -> AnswerResult:
    values = all(mentions(a.text, e) for e in q.expected) if q.expected else None
    citations = not a.unknown_citations and (bool(a.cited) or q.should_decline)
    if q.kind == "unanswerable":
        correct = bool(declined)
    elif q.kind == "general":
        correct = declined is False and citations
    else:
        correct = bool(values) and citations
    correct = correct and not a.cut_off
    return AnswerResult(
        question_id=q.id, kind=q.kind, question=q.text, answer=a.text, values_found=values,
        citations_ok=citations, declined=declined, cut_off=a.cut_off, correct=correct,
        input_tokens=a.input_tokens, output_tokens=a.output_tokens,
    )  # fmt: skip


def score_answers(
    questions: list[Question],
    retriever: Retriever,
    corpus: list[Chunk],
    method: str,
    client: anthropic.Anthropic | None = None,
    model: str | None = None,
    matcher: FundMatcher | None = None,
    on_result=None,
) -> list[AnswerResult]:
    client = client or anthropic.Anthropic()
    results = []
    for q in questions:
        kwargs = {"model": model} if model else {}
        a = ask(q.text, retriever, method=method, corpus=corpus, matcher=matcher,
                client=client, **kwargs)  # fmt: skip
        declined = None
        if q.kind in ("general", "unanswerable"):
            declined = judge_declined(q.text, a.text, client)
        result = check_answer(q, a, declined)
        results.append(result)
        if on_result:
            on_result(result)
    return results


def sample(questions: list[Question], n: int, seed: int = 5) -> list[Question]:
    """A fixed, balanced sample: every general and unanswerable question, 6 comparisons,
    and the rest single-fund questions spread over the templates. Same seed, same sample,
    so runs are comparable."""
    rng = random.Random(seed)
    by_kind: dict[str, list[Question]] = defaultdict(list)
    for q in questions:
        by_kind[q.kind].append(q)
    chosen = by_kind["general"] + by_kind["unanswerable"]
    chosen += rng.sample(by_kind["comparison"], min(6, len(by_kind["comparison"])))
    singles: dict[str, list[Question]] = defaultdict(list)
    for q in by_kind["single"]:
        singles[q.template].append(q)
    pools = [rng.sample(v, len(v)) for v in singles.values()]
    i = 0
    while len(chosen) < n and any(pools):
        pool = pools[i % len(pools)]
        if pool:
            chosen.append(pool.pop())
        i += 1
    return chosen[:n]
