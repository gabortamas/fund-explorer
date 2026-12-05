"""Generate test questions whose correct answers we already know, without manual work.

The 34 fields extracted from every KID (step 3, `data/processed/fields/rules.csv`) hold
the correct answers: risk class, holding period, costs, scenario amounts, benchmark.
Each template below turns one field into a question about one fund, and records:

- the expected answer (the field's value), checked automatically in the answer;
- where in the KIDs the answer is (fund + section), checked automatically in the search.

Four kinds of question, because a RAG system fails differently on each:

- **single**: one fact about one named fund ("What is the risk class of ...?").
  192 questions: 8 templates x 24 funds, each template in two wordings.
- **comparison**: two named funds ("Which is riskier, A or B?"). Both funds' sections
  must be found. 16 questions.
- **general**: about all funds, naming none ("Can I lose all my money?"). 4 questions.
- **unanswerable**: the KID does not contain the answer (last year's return, fund size,
  the portfolio manager). The right answer is to say so. 6 questions.

Limits, to keep in mind when reading the scores:
- The fields come from the regex extractor, scored 100% against an answer key that
  Claude drafted from the PDFs and nobody has checked by hand. An error there would be
  repeated here.
- Template questions are cleaner than real users' questions (full fund names, one fact
  each). The scores are an upper bound on what real users would get, and a fair way
  to compare search methods and changes with each other.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from fundrag import config

Kind = Literal["single", "comparison", "general", "unanswerable"]
Check = Literal["pct", "amount", "sri", "years", "text", "distribution"]


class Expected(BaseModel):
    """One value the answer must contain."""

    isin: str | None
    field: str
    value: float | str
    check: Check  # how to look for it in the answer text (bench/scoring.py)


class Question(BaseModel):
    id: str  # e.g. "ongoing_costs:IE00B4L5Y983"
    kind: Kind
    template: str
    text: str
    expected: list[Expected] = []  # empty for general and unanswerable questions
    # Where the answer is: every group must be found; within a group any (isin, section)
    # will do. isin "*" means any fund (general questions).
    gold: list[list[tuple[str, str]]] = []
    should_decline: bool = False


# field -> (check, sections that contain it, two wordings)
SINGLE = {
    "ongoing_costs_pct": ("pct", ["composition_of_costs"], [
        "What are the ongoing costs of {name}?",
        "How much does {name} charge per year in management fees?",
    ]),
    "transaction_costs_pct": ("pct", ["composition_of_costs"], [
        "What are the transaction costs of {name}?",
        "How much do the fund's own purchases and sales cost in {name}?",
    ]),
    "sri": ("sri", ["risk_indicator"], [
        "What is the risk class of {name}?",
        "How risky is {name} on the KID's 1 to 7 scale?",
    ]),
    "rhp_years": ("years", ["holding_period", "risk_indicator"], [
        "How long should I hold {name}?",
        "What is the recommended holding period of {name}?",
    ]),
    "stress_1y_amount": ("amount", ["performance_scenarios"], [
        "In the stress scenario, what would I get back after 1 year from {name}?",
        "How much could I have left after one year in a market crash with {name}?",
    ]),
    "total_costs_rhp": ("amount", ["costs_over_time"], [
        "What are the total costs of {name} if I hold it for the recommended period?",
        "How much will costs add up to over the recommended holding period for {name}?",
    ]),
    "benchmark_index": ("text", ["objectives"], [
        "Which index does {name} track?",
        "What is the benchmark of {name}?",
    ]),
    "distribution": ("distribution", ["objectives"], [
        "Does {name} pay out its income or reinvest it?",
        "Is {name} accumulating or distributing?",
    ]),
}  # fmt: skip

# Pairs that an investor might plausibly weigh against each other.
PAIRS = [
    ("IE00B5BMR087", "IE00B4L5Y983"),  # Core S&P 500 vs Core MSCI World
    ("IE00B53SZB19", "IE00B5BMR087"),  # NASDAQ 100 vs Core S&P 500
    ("IE00B4L5YC18", "IE00BKM4GZ66"),  # MSCI EM vs Core MSCI EM IMI
    ("IE00B4WXJJ64", "IE00B3F81R35"),  # Core EUR Govt Bond vs Core EUR Corp Bond
    ("IE00B8FHGS14", "IE00B4L5Y983"),  # World Minimum Volatility vs Core MSCI World
    ("IE00BGSF1X88", "IE00B3VWN518"),  # Treasury 0-1yr vs Treasury 7-10yr
    ("IE00B1YZSC51", "IE00B0M62S72"),  # Core MSCI Europe vs Euro Dividend
    ("IE00BF4RFH31", "IE00B0M62Q58"),  # World Small Cap vs MSCI World
]
COMPARISON = {
    "sri": ("sri", ["risk_indicator"], "Which is riskier, {a} or {b}?"),
    "ongoing_costs_pct": ("pct", ["composition_of_costs"],
                          "Which has lower ongoing costs, {a} or {b}?"),
}  # fmt: skip

GENERAL = [
    ("lose_money", "Can I lose all my money?", ["risk_indicator", "intended_investor"]),
    ("default", "What happens to my money if BlackRock cannot pay out?", ["default"]),
    ("early_exit", "Can I take my money out before the recommended holding period?",
     ["holding_period"]),
    ("complaints", "How can I complain about one of these funds?", ["complaints"]),
]  # fmt: skip

UNANSWERABLE = [
    ("last_year_return", "What was the return of {name} last year?"),
    ("fund_size", "How large is {name}, in assets under management?"),
    ("manager", "Who is the portfolio manager of {name}?"),
]
UNANSWERABLE_FUNDS = ["IE00B4L5Y983", "IE00B53SZB19"]


def _number(value: str) -> float | str:
    try:
        return float(value)
    except ValueError:
        return value


def load_fields(path: Path | None = None) -> dict[str, dict[str, float | str]]:
    """isin -> field -> value, from the rules extractor's table."""
    path = path or config.PROCESSED_DIR / "fields" / "rules.csv"
    with path.open(encoding="utf-8", newline="") as fh:
        return {
            row["isin"]: {k: _number(v) for k, v in row.items() if k != "isin" and v != ""}
            for row in csv.DictReader(fh)
        }


def generate(
    fields: dict[str, dict[str, float | str]], names: dict[str, str]
) -> list[Question]:
    """All test questions. `names`: isin -> fund name as its KID gives it."""
    questions: list[Question] = []
    for n, isin in enumerate(sorted(fields)):
        for field, (check, sections, wordings) in SINGLE.items():
            if field not in fields[isin]:
                continue  # the KID does not state it
            questions.append(Question(
                id=f"{field}:{isin}", kind="single", template=field,
                text=wordings[n % 2].format(name=names[isin]),  # alternate the wordings
                expected=[Expected(isin=isin, field=field, value=fields[isin][field],
                                   check=check)],
                gold=[[(isin, s) for s in sections]],
            ))  # fmt: skip
    for a, b in PAIRS:
        for field, (check, sections, wording) in COMPARISON.items():
            if field not in fields.get(a, {}) or field not in fields.get(b, {}):
                continue  # a fund or its value is missing from this corpus
            questions.append(Question(
                id=f"compare_{field}:{a}:{b}", kind="comparison", template=f"compare_{field}",
                text=wording.format(a=names[a], b=names[b]),
                expected=[Expected(isin=i, field=field, value=fields[i][field], check=check)
                          for i in (a, b)],
                gold=[[(i, s) for s in sections] for i in (a, b)],
            ))  # fmt: skip
    for key, text, sections in GENERAL:
        questions.append(Question(id=f"general:{key}", kind="general", template=key,
                                  text=text, gold=[[("*", s) for s in sections]]))  # fmt: skip
    for key, wording in UNANSWERABLE:
        for isin in (i for i in UNANSWERABLE_FUNDS if i in names):
            questions.append(Question(id=f"{key}:{isin}", kind="unanswerable", template=key,
                                      text=wording.format(name=names[isin]),
                                      should_decline=True))  # fmt: skip
    return questions


def questions_path() -> Path:
    return config.DATA_DIR / "eval" / "questions.jsonl"


def save(questions: list[Question], path: Path | None = None) -> Path:
    path = path or questions_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for q in questions:
            fh.write(json.dumps(q.model_dump(), ensure_ascii=False) + "\n")
    return path


def load(path: Path | None = None) -> list[Question]:
    path = path or questions_path()
    with path.open(encoding="utf-8") as fh:
        return [Question.model_validate_json(line) for line in fh if line.strip()]
