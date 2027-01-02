"""Tests for the answering agent: its tools (rag/tools.py) on a tiny collection, and the
loop (rag/agent.py) with a fake Claude that follows a script."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace as NS

import pytest

from fundrag.funds import Funds, ShareClass
from fundrag.index.chunk import Chunk
from fundrag.index.fundmatch import FundMatcher
from fundrag.index.keyword import KeywordIndex
from fundrag.rag.agent import LAST_ROUND, ask_agent
from fundrag.rag.tools import Toolbox, tool_definitions

A, B, C = "IE0000000001", "IE0000000002", "IE0000000003"
FUNDS = Funds([
    ShareClass(isin=A, share_class="USD Accu", fund="T Core Big World UCITS ETF", umbrella="U",
               issuer="T", source_doc_id="a"),
    ShareClass(isin=B, share_class="USD Dist", fund="T Big World UCITS ETF", umbrella="V",
               issuer="T", source_doc_id="b"),
    ShareClass(isin=C, share_class="EUR Dist", fund="T Euro Government Bond UCITS ETF",
               umbrella="V", issuer="T", source_doc_id="c"),
])  # fmt: skip
FIELDS = {
    A: {"sri": 4.0, "ongoing_costs_pct": 0.2, "benchmark_index": "Big World Index"},
    B: {"sri": 4.0, "ongoing_costs_pct": 0.5, "benchmark_index": "Big World Index"},
    C: {"sri": 2.0, "ongoing_costs_pct": 0.1, "benchmark_index": "Euro Treasury Index"},
}


def chunk(isin: str, key: str, path: list[str], text: str, n: int = 0, **kw) -> Chunk:
    base = {
        "chunk_id": f"{isin}:{key}:{n}", "doc_id": isin, "doc_type": "priips_kid", "issuer": "T",
        "isins": [isin], "fund_name": f"Fund {isin}", "doc_date": date(2026, 9, 3),
        "section_key": key, "section_path": path, "page_start": 3, "page_end": 3, "piece": n,
        "header": "", "text": text,
    }  # fmt: skip
    return Chunk(**(base | kw))


PROSPECTUS = {"doc_id": "p", "doc_type": "prospectus", "doc_date": date(2026, 11, 30)}
CORPUS = [
    *(chunk(i, "costs", ["Costs"], "The seller may charge you other costs.") for i in (A, B, C)),
    *(chunk(i, "composition_of_costs", ["Costs", "Composition"],
            f"Ongoing costs {FIELDS[i]['ongoing_costs_pct']}%. We charge no exit fee.")
      for i in (A, B, C)),
    *(chunk(i, "risk_indicator", ["Risk"], f"Class {FIELDS[i]['sri']:g} of 7.", page_start=2,
            page_end=2) for i in (A, B, C)),
    chunk(A, "fund_expenses/core", ["EXPENSES", "Fee table"],
          "- Unhedged Share Classes: 0.30%", scope="fund", **PROSPECTUS),
    *(chunk(A, "risks", ["RISKS"], f"Risk factor {n}: " + "danger " * 600, n, scope="umbrella",
            **PROSPECTUS) for n in range(7)),
]  # fmt: skip


@pytest.fixture
def box() -> Toolbox:
    kinds = {A: "equity", B: "equity", C: "bond"}
    return Toolbox(FUNDS, FIELDS, CORPUS, KeywordIndex(CORPUS), FundMatcher(FUNDS), kinds)


# --- find_funds --------------------------------------------------------------------------


def found(text: str) -> list[str]:
    return [line[2:14] for line in text.splitlines() if line.startswith("- ")]


def test_find_funds_returns_every_candidate(box):
    assert found(box.find_funds("Big World")) == [A, B]
    assert found(box.find_funds("")) == [A, B, C]


def test_find_funds_forgives_typos_and_descriptions(box):
    assert found(box.find_funds("euro goverment bnd")) == [C]
    assert found(box.find_funds("bonds")) == [C]


def test_find_funds_says_what_did_not_fit(box):
    assert "Words that fit none of them: vanguard" in box.find_funds("Vanguard Big World")
    assert "No fund fits" in box.find_funds("tesla")


# --- look_up_fields ----------------------------------------------------------------------


def test_look_up_sorts_filters_and_names_the_source(box):
    text = box.look_up_fields(["ongoing_costs_pct"], sort_by="ongoing_costs_pct")
    rows = [line.split(" | ")[1:] for line in text.splitlines() if " | IE" in line]
    assert [r[0] for r in rows] == [C, A, B]
    assert rows[0] == [C, "0.1", "KID 2026-09-03, p. 3"]
    cheap = box.look_up_fields(["sri"], where=[{"field": "asset_class", "op": "=", "value": "Bond"},
                                               {"field": "sri", "op": "<=", "value": "3"}])
    assert C in cheap and A not in cheap and "p. 2" in cheap


def test_money_always_comes_with_its_example_amount_and_currency(box):
    header = box.look_up_fields(["total_costs_1y"]).splitlines()[1]
    assert header == "fund | ISIN | total_costs_1y | example_amount | currency | source"


def test_look_up_warns_when_the_prospectus_disagrees(box):
    text = box.look_up_fields(["ongoing_costs_pct"], [A])
    assert "Attention: the prospectus gives another yearly fee" in text and "0.30%" in text
    assert "Attention" not in box.look_up_fields(["ongoing_costs_pct"], [B])


def _mixed_box() -> Toolbox:
    """Three funds of two providers, meant to be held for 30 days, 5 years and 5 years."""
    funds = Funds([r.model_copy(update={"issuer": "V" if r.isin == C else "T"}) for r in FUNDS.rows])
    fields = {
        A: {"rhp_years": 5.0, "total_costs_rhp": 180.0, "stress_1y_amount": 7000.0},
        B: {"rhp_years": 5.0, "total_costs_rhp": 50.0, "stress_1y_amount": 6000.0},
        C: {"rhp_years": 0.0822, "total_costs_rhp": 1.0, "stress_rhp_return_pct": -0.1},
    }
    return Toolbox(funds, fields, CORPUS, KeywordIndex(CORPUS), FundMatcher(funds))


def test_different_holding_periods_are_never_ranked_together():
    """1 USD after 30 days is not "cheaper" than 50 USD after 5 years."""
    table = _mixed_box().look_up_fields(["total_costs_rhp"], sort_by="total_costs_rhp")
    lines = table.splitlines()
    heads = [n for n, line in enumerate(lines) if line.startswith("-- recommended")]
    assert [lines[n] for n in heads] == [
        "-- recommended holding period: 30 days; 1 share class(es) --",
        "-- recommended holding period: 5 years; 2 share class(es) --",
    ]
    assert C in lines[heads[0] + 1] and B in lines[heads[1] + 1] and A in lines[heads[1] + 2]
    assert "cannot be compared between the blocks" in table and "ongoing_costs_pct" in table


def test_one_holding_period_gives_a_plain_table():
    table = _mixed_box().look_up_fields(["total_costs_rhp"], isins=[A, B])
    assert "--" not in table and "Attention" not in table
    assert "rhp_years" in table  # the period is always shown


def test_short_holding_periods_are_explained():
    box = _mixed_box()
    assert "no values after 1 year" in box.look_up_fields(["stress_1y_amount"])
    table = box.look_up_fields(["stress_rhp_return_pct"], isins=[C])
    assert "30 days" in table and "not a yearly average" in table


def test_the_provider_can_be_asked_for():
    box = _mixed_box()
    where = [{"field": "issuer", "op": "=", "value": "v"}]
    assert C in (table := box.look_up_fields(["rhp_years"], where=where)) and A not in table


def test_mistakes_come_back_as_messages(box):
    for name, arguments, message in [
        ("look_up_fields", {"fields": ["risk"]}, "Unknown field 'risk'"),
        ("look_up_fields", {"field": ["sri"]}, "Wrong arguments"),
        ("look_up_fields", {"fields": ["sri"], "isins": ["X"]}, "Not in the collection: X"),
        ("look_up_fields", {"fields": ["sri"], "where": [{"field": "sri", "op": "<", "value": "low"}]},
         "is a number"),
        ("read_section", {"isin": B, "document": "prospectus", "section": "risks"}, "no prospectus"),
        ("read_section", {"isin": A, "document": "prospectus", "section": "risk"}, "mean: risks?"),
        ("search", {"query": " "}, "empty"),
        ("fly", {}, "Unknown tool"),
    ]:  # fmt: skip
        text, is_error = box.call(name, arguments)
        assert is_error and message in text, (name, text)


# --- read_section, search, numbering -------------------------------------------------------


def test_a_section_comes_with_its_subsections(box):
    text = box.read_section(A, "kid", "costs")
    assert "[1] Costs" in text and "no exit fee" in text and "Class 4" not in text


def test_long_sections_come_in_parts(box):
    assert "This is part 2 of 4" in box.read_section(A, "prospectus", "risks", part=2)
    assert box.call("read_section", {"isin": A, "document": "prospectus", "section": "risks",
                                     "part": 9})[1]  # fmt: skip


def test_search_says_where_a_passage_stands(box):
    text = box.search("danger", [A], "prospectus")
    assert "(section risks, part 1 of 4)" in text
    assert "Ongoing costs" not in text  # only the prospectus was asked for


def test_sources_are_numbered_once_over_all_tools(box):
    box.look_up_fields(["sri"])
    first = box.read_section(A, "kid", "composition_of_costs")
    again = box.read_section(A, "kid", "costs")
    assert "[2] Costs > Composition" in first
    assert "[2] was already shown above" in again and "[3] Costs" in again
    assert [p.n for p in box.passages] == [1, 2, 3]


# --- the loop ----------------------------------------------------------------------------


def says(text):
    return NS(type="text", text=text)


def uses(name, **arguments):
    return NS(type="tool_use", id=f"id_{name}", name=name, input=arguments)


class ScriptedClaude:
    """Replies with the given turns, one after the other, and keeps what it was sent."""

    def __init__(self, *turns):
        self.turns, self.sent, self.messages = list(turns), [], self

    def create(self, **kwargs):
        self.sent.append(kwargs | {"messages": list(kwargs["messages"])})
        blocks = self.turns.pop(0)
        stop = "tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn"
        usage = NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=90,
                   cache_creation_input_tokens=None)  # fmt: skip
        return NS(content=blocks, stop_reason=stop, usage=usage)


def test_the_loop_runs_tools_until_claude_answers(box):
    claude = ScriptedClaude(
        [says("I look for the fund."), uses("find_funds", text="Core Big World")],
        [uses("look_up_fields", fields=["sri"], isins=[A]),
         uses("read_section", isin=A, document="kid", section="costs")],
        [says("Risk class 4 [1]; no exit fee [3].")],
    )  # fmt: skip
    seen = []
    answer = ask_agent("How risky is Core Big World?", box, client=claude, on_step=seen.append)
    assert answer.text == "Risk class 4 [1]; no exit fee [3]." and answer.rounds == 3
    assert answer.cited == [1, 3] and answer.unknown_citations == [] and not answer.cut_off
    assert [s.kind for s in answer.steps] == ["think", "tool", "result", "tool", "result", "tool",
                                              "result"] and seen == answer.steps  # fmt: skip
    assert answer.input_tokens == 300 and answer.output_tokens == 15
    # Both results of the second round went back together, each matched to its call.
    results = claude.sent[2]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["id_look_up_fields", "id_read_section"]
    marks = [b for m in claude.sent[2]["messages"] if isinstance(m["content"], list)
             for b in m["content"] if isinstance(b, dict) and "cache_control" in b]  # fmt: skip
    assert len(marks) == 1


def test_claude_hears_about_its_mistake_and_goes_on(box):
    claude = ScriptedClaude([uses("look_up_fields", fields=["risk"])], [says("I cannot say.")])
    answer = ask_agent("q", box, client=claude)
    sent_back = claude.sent[1]["messages"][-1]["content"][0]
    assert sent_back["is_error"] and "Unknown field" in sent_back["content"]
    assert answer.steps[1].kind == "error" and answer.text == "I cannot say."


def test_the_budget_ends_the_search(box):
    claude = ScriptedClaude([uses("find_funds", text="")], [uses("find_funds", text="")],
                            [says("This is all I found.")])  # fmt: skip
    answer = ask_agent("q", box, client=claude, max_rounds=3)
    assert [s["tool_choice"]["type"] for s in claude.sent] == ["auto", "auto", "none"]
    assert claude.sent[2]["messages"][-1]["content"][-1]["text"] == LAST_ROUND
    assert answer.text == "This is all I found." and answer.rounds == 3


def test_tool_descriptions_name_the_real_sections():
    tools = {t["name"]: t for t in tool_definitions(CORPUS)}
    assert list(tools) == ["find_funds", "look_up_fields", "read_section", "search"]
    assert "risk_indicator" in tools["read_section"]["description"]
    assert "Prospectus sections: fund_expenses, risks." in tools["read_section"]["description"]
