"""Naive RAG: search, then let Claude answer from what was found, and nothing else.

"RAG" = retrieval-augmented generation. Instead of asking Claude from its memory (which
may be outdated, wrong for this fund, or made up), we first *retrieve* the relevant KID
passages and put them in the request; Claude must *generate* its answer from them and
cite each claim. Every number can then be traced to a page of a KID.

"Naive" because it is the simplest version, one fixed pipeline with no decisions:

    question -> search (hybrid by default, top 25)
             -> merge identical passages (index/dedupe.py), keep the best 5
             -> one call to Claude with the question and the numbered passages
             -> answer with citations [1], [2] + the list of sources

It is the baseline that step 5 scores, and that the agent (steps 6-7) must beat: the
agent will decide for itself what to search, filter by fund, look up structured fields
or search again when the first passages do not answer the question.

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
from fundrag.index.dedupe import Passage, merge_duplicates

DEFAULT_MODEL = os.environ.get("FUNDRAG_ANSWER_MODEL", "claude-sonnet-5-5")
SEARCH_DEPTH = 25  # results fetched before merging duplicates
MAX_TOKENS = 1024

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
    asked_at: datetime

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


def ask(
    question: str,
    retriever: Retriever,
    *,
    method: str = "hybrid",
    k: int = 5,
    filters: Filters | None = None,
    corpus: list[Chunk] | None = None,
    client: anthropic.Anthropic | None = None,
    model: str = DEFAULT_MODEL,
) -> Answer:
    """Search, merge duplicates, and have Claude answer from the passages only.

    `corpus` (all chunks) lets a passage list every fund whose KID has the same text,
    not only those the search returned. `client` can be swapped for a fake in tests.
    """
    hits = retriever.search(question, k=SEARCH_DEPTH, filters=filters)
    if corpus is not None and filters:
        corpus = [c for c in corpus if filters.allows(c)]
    passages = merge_duplicates(hits, k=k, corpus=corpus)
    now = datetime.now(UTC)
    if not passages:  # nothing to answer from: do not pay for a call
        return Answer(question=question, method=method, passages=[], asked_at=now,
                      text="No KID passage matched this question, so I cannot answer it "
                           "from the documents.")  # fmt: skip

    client = client or anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    user = f"<passages>\n{format_passages(passages)}\n</passages>\n\nQuestion: {question}"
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
        asked_at=now,
    )


def save_answer(answer: Answer, runs_dir: Path | None = None) -> Path:
    """Write the full record to data/rag_runs/<time>.json (for you and for step 5)."""
    runs_dir = runs_dir or config.DATA_DIR / "rag_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"{answer.asked_at:%Y%m%d_%H%M%S}.json"
    record = answer.model_dump(mode="json")
    record["cited"] = answer.cited
    for saved, passage in zip(record["passages"], answer.passages, strict=True):
        saved["source"] = passage.source  # readable summary next to the full chunks
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    return path
