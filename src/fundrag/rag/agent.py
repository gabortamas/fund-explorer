"""The answering agent: Claude decides where to look, looks, and decides again.

The simple version (rag/answer.py) is a fixed recipe: search once, answer. Measured on
the hard questions (31 December), it was right 18 of 18 times when that one search had
found the sources, and 0 of 13 times when it had not. So the agent gets what the recipe
lacks: a choice of tools, and another try.

The whole idea is one loop:

    1. Send Claude the question, the list of tools, and everything that happened so far.
    2. Claude replies, either with tool calls ("look up these fields") or with an answer.
    3. Tool calls: run them here (rag/tools.py), add the results to the conversation,
       and go back to 1.
       Answer: done.

Claude has no memory between two requests. "Everything that happened so far" is the list
`messages` below, which grows by two entries per round (Claude's reply, our results) and
is sent again in full each time. That is why an agent costs more than one call.

Three safeguards:

- **A budget.** After MAX_ROUNDS requests the tools are taken away (`tool_choice: none`),
  so that Claude must answer with what it has. Without a limit, a confused agent could
  go on searching, and costing money, for ever.
- **Only what the tools returned may be used, and every claim is cited** by the number of
  the text or table it comes from. Code checks that cited numbers exist.
- **A record.** Every step is kept in `AgentAnswer.steps`: what Claude said, which tool it
  called with which arguments, what came back. When an answer is wrong, this shows where
  it went wrong.

The collector agent (collect/agent.py) is built on the same loop, with other tools.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from datetime import UTC, datetime

import anthropic
from pydantic import BaseModel

from fundrag.rag.answer import DEFAULT_MODEL as ANSWER_MODEL
from fundrag.rag.answer import MAX_TOKENS, Answer
from fundrag.rag.tools import Toolbox, tool_definitions

DEFAULT_MODEL = os.environ.get("FUNDRAG_ANSWER_AGENT_MODEL", ANSWER_MODEL)
MAX_ROUNDS = 8  # requests to Claude per question; the last one must be the answer

SYSTEM_PROMPT = """\
You answer questions from ordinary investors about EU investment funds. You have tools \
that look into a collection of fund documents: Key Information Documents (KIDs, one per \
share class) and prospectuses (one per umbrella company, covering many funds; only some \
funds have one in the collection).

How to work:
- Decide what the question needs: exact values or comparisons (look_up_fields), \
explanations and rules (search, read_section), or both.
- If a fund is named, get its ISIN with find_funds first. If several funds fit the name, \
answer for each of them and say so. If none fits, say that the fund is not in the \
collection; do not answer for a similar fund instead.
- Call several tools in one turn when they do not depend on each other.
- If a text refers to another section, or a table or list breaks off, read on there \
before you answer.
- Before you say that the documents do not contain something, look in a second way: other \
words, the other document, or the section where it should stand. Then stop; not \
everything is in these documents.
- Stop as soon as you can answer. Do not collect more than the question needs.

Rules for the answer:
- Use only what the tools returned. Do not add facts from your own knowledge, even if \
you know them.
- Cite every factual statement with the number of the text or table it comes from in \
square brackets, e.g. [2]. The list of find_funds has no number and needs no citation. \
Copy numbers (costs, percentages, risk classes, years) exactly.
- If the answer is missing or incomplete, say so plainly and say what is missing. Do not \
guess.
- A general part of a prospectus may contain a limit for all funds and elsewhere a lower \
one for a single fund. Use a value only if it clearly belongs to the fund asked about.
- If two documents give different values for the same thing, report both, each with its \
document and date, and say that they differ. Do not pick one silently.
- Explain in plain language for someone without financial training; explain a technical \
term the first time you use it.
- Inform, never advise: do not recommend buying, selling or choosing a fund, and do not \
say whether a fund suits the person. If asked, give the facts that matter for that \
decision instead: risk class, possible losses, recommended holding period and costs.
- Be concise: the answer in the first sentence, then only the details that support it."""

LAST_ROUND = "This was the last look-up. Answer now with what you have, and say what is missing."


class Step(BaseModel):
    kind: str  # "think" = what Claude says in between, "tool" = a call, "result", "error"
    text: str


class AgentAnswer(Answer):
    """An Answer (so the same checks and the same scoring apply) plus how it came about."""

    steps: list[Step] = []  # noqa: RUF012  (pydantic copies defaults)
    rounds: int = 0  # requests to Claude


def ask_agent(
    question: str,
    toolbox: Toolbox,
    *,
    client: anthropic.Anthropic | None = None,
    model: str = DEFAULT_MODEL,
    max_rounds: int = MAX_ROUNDS,
    on_step: Callable[[Step], None] | None = None,
) -> AgentAnswer:
    """Answer one question. `toolbox` must be new: it numbers the sources of one answer.
    `on_step` is called after every step, e.g. to print it."""
    client = client or anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    tools = tool_definitions(toolbox.corpus)
    # "cache_control" lets Anthropic keep what comes before it for a few minutes, so that
    # sending the same instructions again in the next round costs a tenth.
    system = [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}]
    messages: list[dict] = [{"role": "user", "content": question}]
    steps: list[Step] = []
    tokens_in = tokens_out = 0

    def log(kind: str, text: str) -> None:
        steps.append(Step(kind=kind, text=text))
        if on_step:
            on_step(steps[-1])

    for round_ in range(1, max_rounds + 1):
        last = round_ == max_rounds
        response = client.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            system=system,
            tools=tools,
            tool_choice={"type": "none"} if last else {"type": "auto"},
            messages=messages,
        )
        tokens_in += _input_tokens(response.usage)
        tokens_out += response.usage.output_tokens or 0
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        calls = [b for b in response.content if b.type == "tool_use"]
        if last or response.stop_reason != "tool_use" or not calls:
            break  # no more tool calls: `text` is the answer

        if text:
            log("think", text)
        # Claude's reply goes into the conversation unchanged (it may contain thinking
        # blocks, which the API wants back as they were) ...
        messages.append({"role": "assistant", "content": response.content})
        # ... followed by one result for every call, matched by its id.
        results = []
        for call in calls:
            log("tool", f"{call.name}({json.dumps(call.input, ensure_ascii=False)})")
            output, is_error = toolbox.call(call.name, dict(call.input))
            log("error" if is_error else "result", output)
            results.append({"type": "tool_result", "tool_use_id": call.id, "content": output,
                            "is_error": is_error})  # fmt: skip
        if round_ == max_rounds - 1:
            results.append({"type": "text", "text": LAST_ROUND})
        _move_cache_mark(messages, results)
        messages.append({"role": "user", "content": results})

    return AgentAnswer(
        question=question,
        text=text,
        passages=toolbox.passages,
        method="agent",
        model=model,
        input_tokens=tokens_in,
        output_tokens=tokens_out,
        stop_reason=response.stop_reason,
        asked_at=datetime.now(UTC),
        steps=steps,
        rounds=round_,
    )


def _move_cache_mark(messages: list[dict], results: list[dict]) -> None:
    """Put the "keep everything up to here" mark on the newest results, and only there
    (the API allows four marks per request)."""
    for message in messages:
        if isinstance(message["content"], list):
            for block in message["content"]:
                if isinstance(block, dict):
                    block.pop("cache_control", None)
    results[-1]["cache_control"] = {"type": "ephemeral"}


def _input_tokens(usage) -> int:
    """All tokens Claude read, including those from the cache (which cost much less)."""
    parts = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    return sum(getattr(usage, p, 0) or 0 for p in parts)
