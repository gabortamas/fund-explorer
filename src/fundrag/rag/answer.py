"""Naive RAG: search, then let Claude answer from what was found, and nothing else.

"RAG" = retrieval-augmented generation. Instead of asking Claude from its memory (which
may be outdated, wrong for this fund, or made up), we first *retrieve* the relevant KID
passages and put them in the request; Claude must *generate* its answer from them and
cite each claim. Every number can then be traced to a page of a KID.

"Naive" because it is the simplest version, one fixed pipeline with no decisions:

    question -> choose the passages (rag/retrieve.py): recognise the fund, search its
                KID and its prospectus, merge identical passages
             -> one call to Claude with the question and the numbered passages
             -> answer with citations [1], [2] + the list of sources

It is the baseline that step 5 scores, and that the agent (steps 6-7) must beat: the
agent will decide for itself what to search, look up structured fields or search again
when the first passages do not answer the question.

Rules Claude gets (the system prompt below): use only the passages; cite them; say so
when they do not contain the answer; explain in plain language; never recommend what to
buy (see README, "Product": informing, not advising).

Every answer is saved to data/rag_runs/ (question, passages, answer, tokens), so step 5
and you can look back at what the pipeline saw and said.
"""

from __future__ import annotations

import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path

import anthropic
from pydantic import BaseModel

from fundrag import config
from fundrag.index.base import Filters, Retriever
from fundrag.index.chunk import Chunk
from fundrag.index.dedupe import Passage
from fundrag.index.fundmatch import FundMatcher, FundMention
from fundrag.rag.retrieve import K, Retrieved, retrieve

DEFAULT_MODEL = os.environ.get("FUNDRAG_ANSWER_MODEL", "claude-sonnet-5-5")
# The longest answer allowed, in tokens (about 3/4 of a word each). It is a safety stop,
# not a target: you pay only for what is written. It was 1,024 until 26 December, which
# cut 3 of 40 answers off in mid-sentence. Newer models also count their thinking here.
MAX_TOKENS = 8192

SYSTEM_PROMPT = """\
You answer questions from ordinary investors about EU investment funds, using only the \
numbered passages from fund documents given with each question: Key Information \
Documents (KIDs, one per share class) and prospectuses (one per umbrella company, \
covering many funds).

Rules:
- Use only the passages. Do not add facts from your own knowledge, even if you know them.
- Cite every factual statement with the passage number in square brackets, e.g. [2]. \
Copy numbers (costs, percentages, risk classes, years) exactly as the passage gives them.
- If the passages do not answer the question, or only partly, say so plainly and say \
what is missing. Do not guess.
- When a passage is identical in the KIDs of several funds, say that it applies to \
those funds; when passages differ between funds, keep the funds apart.
- A prospectus passage marked as applying to every fund of an umbrella may still contain \
lines or table rows about one particular fund. Use such a line only if the passage \
clearly ties it to the fund asked about; if it is unclear which fund a value belongs \
to, say so instead of guessing.
- If two documents give different values for the same thing, report both, each with its \
document and date, and say that they differ. Do not pick one silently.
- If a note says that a name in the question can mean several funds, say so in one \
sentence and answer for each of them.
- Explain in plain language for someone without financial training; explain a technical \
term the first time you use it.
- Inform, never advise: do not recommend buying, selling or choosing a fund, and do not \
say whether a fund suits the person. If asked, explain which facts in the KID matter \
for that decision instead.
- Be concise: a short answer first, then the details that support it."""


class Answer(BaseModel):
    question: str
    text: str  # Claude's answer, with [n] citations
    passages: list[Passage]
    method: str
    model: str | None = None  # None when Claude was not asked (nothing found)
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str | None = None  # why Claude stopped: "end_turn" = it was finished
    mentions: list[FundMention] = []  # funds recognised in the question
    query: str | None = None  # the words really searched for
    not_searched: list[str] = []  # funds left out because the question named too many
    asked_at: datetime

    @property
    def cut_off(self) -> bool:
        """The answer hit MAX_TOKENS and ends in the middle: never count it as correct."""
        return self.stop_reason == "max_tokens"

    @property
    def cited(self) -> list[int]:
        """Passage numbers the answer actually cites, in order of first use."""
        numbers = [int(n) for group in re.findall(r"\[([\d,\s]+)\]", self.text)
                   for n in re.split(r"[,\s]+", group) if n]  # fmt: skip
        return list(dict.fromkeys(numbers))

    @property
    def unknown_citations(self) -> list[int]:
        """Cited numbers that match no passage: a sign the answer is not grounded."""
        valid = {p.n for p in self.passages}
        return [n for n in self.cited if n not in valid]


def format_passages(passages: list[Passage]) -> str:
    """The passages as Claude sees them: numbered, with their source and funds."""
    blocks = []
    for p in passages:
        funds = "; ".join(f"{c.fund_name} ({', '.join(c.isins)})" for c in p.chunks)
        blocks.append(
            f'<passage n="{p.n}">\n'
            f"Section: {p.section_title}\n"
            f"Source: {p.source}\n"
            f"Applies to: {funds}\n\n"
            f"{p.text}\n"
            f"</passage>"
        )
    return "\n\n".join(blocks)


def notes(found: Retrieved) -> str:
    """What Claude must know about how the question's fund names were understood."""
    lines = [f'Note: "{m.text}" can mean {len(m.names)} funds in this collection: '
             + "; ".join(f"{n} ({i})" for n, i in zip(m.names, m.isins, strict=True)) + "."
             for m in found.mentions if m.ambiguous]  # fmt: skip
    if found.not_searched:
        lines.append("Note: the question names too many funds to search them all. Not "
                     "searched: " + "; ".join(found.not_searched) + ". Say so.")  # fmt: skip
    return "\n".join(lines) + "\n\n" if lines else ""


def ask(
    question: str,
    retriever: Retriever,
    *,
    method: str = "hybrid",
    k: int = K,
    filters: Filters | None = None,
    corpus: list[Chunk] | None = None,
    matcher: FundMatcher | None = None,
    client: anthropic.Anthropic | None = None,
    model: str = DEFAULT_MODEL,
) -> Answer:
    """Choose the passages (rag/retrieve.py) and have Claude answer from them only.

    `corpus` (all chunks) lets a passage list every fund whose KID has the same text, and
    tells which document types there are. `matcher` recognises fund names; without it
    no fund is singled out. `k`: see rag/retrieve.py. `client` can be swapped for a fake
    in tests.
    """
    found = retrieve(question, retriever, corpus, matcher=matcher, filters=filters, k=k)
    passages = found.passages
    understood = {"mentions": found.mentions, "query": found.query,
                  "not_searched": found.not_searched}  # fmt: skip
    now = datetime.now(UTC)
    if not passages:  # nothing to answer from: do not pay for a call
        return Answer(question=question, method=method, passages=[], asked_at=now, **understood,
                      text="No passage matched this question, so I cannot answer it "
                           "from the documents.")  # fmt: skip

    client = client or anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    user = f"<passages>\n{format_passages(passages)}\n</passages>\n\n{notes(found)}Question: {question}"
    response = client.messages.create(
        model=model,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user}],
    )
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    return Answer(
        question=question,
        text=text,
        passages=passages,
        method=method,
        model=model,
        input_tokens=response.usage.input_tokens or 0,
        output_tokens=response.usage.output_tokens or 0,
        stop_reason=response.stop_reason,
        asked_at=now,
        **understood,
    )


def save_answer(answer: Answer, runs_dir: Path | None = None) -> Path:
    """Write the full record to data/rag_runs/<time>.json (for you and for step 5)."""
    runs_dir = runs_dir or config.DATA_DIR / "rag_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{answer.asked_at:%Y%m%d_%H%M%S}.json"
    record = answer.model_dump(mode="json")
    record["cited"] = answer.cited
    record["cut_off"] = answer.cut_off
    for saved, passage in zip(record["passages"], answer.passages, strict=True):
        saved["source"] = passage.source  # readable summary next to the full chunks
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    return path
