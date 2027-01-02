"""The four tools of the answering agent. Plain code: no Claude in this file.

An agent is Claude plus tools plus a loop (the loop is in rag/agent.py). A **tool** is
an ordinary Python function that Claude may ask us to run. Claude never runs anything
itself. It sees a description ("TOOLS" below), replies "please call look_up_fields with
these arguments", we call the function here and send the text it returns back to Claude.

    find_funds        which funds fit this name?               (the fund list)
    look_up_fields    exact values; sort, filter, compare      (the table from step 3)
    read_section      open one section of a document           (the chunks, in order)
    search            find passages about something            (the search from step 4)

Three ideas hold them together, all in `Toolbox`:

- **One numbering for everything.** Each piece of text and each table a tool returns
  gets a number [1], [2], ... that goes on counting over all calls. The answer cites
  these numbers, exactly as in the simple version, so the same checks work.
- **Nothing is sent twice.** If a passage comes up again, the tool only says "see [3]".
  That saves tokens, and tokens are money.
- **Errors are messages.** If Claude asks for a field or section that does not exist, the
  tool does not crash. It answers "unknown section, these exist: ...", and Claude can
  correct itself, as a person would.

A `Toolbox` belongs to one question: it remembers what has been shown so far.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

from fundrag.extract.schema import COLUMNS, KidFields
from fundrag.funds import Funds, ShareClass
from fundrag.index.base import Filters, Retriever
from fundrag.index.chunk import Chunk
from fundrag.index.dedupe import Passage
from fundrag.index.fundmatch import FundMatcher, issuer_names, issuers_in
from fundrag.rag.retrieve import MAX_FUNDS, retrieve

SECTION_LIMIT = 12_000  # characters of a section per call; longer ones come in parts
DOCUMENTS = {"kid": "priips_kid", "prospectus": "prospectus"}

# Which KID section each field was read from, so that a value can be cited with its page.
_SECTION_OF_FIELD = {
    "sri": "risk_indicator", "rhp_years": "holding_period", "example_amount": "costs_over_time",
    "share_class": "product", "distribution": "objectives", "currency": "objectives",
    "benchmark_index": "objectives", "management_style": "objectives",
    "total_costs_1y": "costs_over_time", "total_costs_rhp": "costs_over_time",
    "annual_cost_impact_1y_pct": "costs_over_time",
    "annual_cost_impact_rhp_pct": "costs_over_time",
    "entry_cost_pct": "composition_of_costs", "exit_cost_pct": "composition_of_costs",
    "ongoing_costs_pct": "composition_of_costs", "transaction_costs_pct": "composition_of_costs",
    "performance_fee_pct": "composition_of_costs",
}  # fmt: skip  (everything else: performance_scenarios)

_FIELDS = [c for c in COLUMNS if c != "isin"]
_FROM_LIST = ["issuer", "asset_class"]  # not from the documents but from our own fund list
# Values "at the recommended holding period". 50 USD after 5 years and 1 USD after 30 days
# say nothing about which fund is cheaper, so they are only compared within one period.
# (annual_cost_impact_rhp_pct is not here: it is per year, made for comparing.)
_AT_RHP = {
    c for c in _FIELDS if c == "total_costs_rhp" or c.endswith(("_rhp_amount", "_rhp_return_pct"))
}
_OPERATORS = {
    "=": lambda a, b: a == b, "!=": lambda a, b: a != b,
    "<": lambda a, b: a < b, "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
    "contains": lambda a, b: str(b).lower() in str(a).lower(),
}  # fmt: skip


class ToolError(ValueError):
    """A request Claude can correct; the text is sent back to it."""


@dataclass
class Toolbox:
    funds: Funds
    fields: dict[str, dict[str, float | str]]  # isin -> field -> value
    corpus: list[Chunk]
    retriever: Retriever
    matcher: FundMatcher
    asset_classes: dict[str, str] = field(default_factory=dict)  # isin -> "bond", ...
    passages: list[Passage] = field(default_factory=list)  # everything shown so far

    # --- what the loop uses ---------------------------------------------------------------

    def call(self, name: str, arguments: dict) -> tuple[str, bool]:
        """Run one tool. Returns (text for Claude, is it an error?)."""
        tool = {"find_funds": self.find_funds, "look_up_fields": self.look_up_fields,
                "read_section": self.read_section, "search": self.search}.get(name)  # fmt: skip
        if tool is None:
            return f"Unknown tool {name!r}.", True
        try:
            return tool(**arguments), False
        except ToolError as err:
            return str(err), True
        except TypeError as err:  # a missing or unexpected argument, or a wrong type
            return f"Wrong arguments for {name}: {err}", True

    # --- tool 1: find funds ---------------------------------------------------------------

    def find_funds(self, text: str = "") -> str:
        """Every fund that fits a name as people type it. Empty text lists all funds."""
        rows, unmatched = list(self.funds.rows), []
        if text.strip():
            rows, unmatched = self._rows_for(text)
        everything = f"The collection holds {len(self.funds.rows)} share classes, all from " + (
            ", ".join(sorted({r.issuer for r in self.funds.rows})) + "."
        )
        if not rows:
            others = self._of_other_providers(text)
            return (f"No fund fits {text!r}. {everything} "
                    + (f"Funds of other providers that fit: {others}. " if others else "")
                    + "Call find_funds with an empty text to see them all.")  # fmt: skip
        lines = [f"{len(rows)} share class(es) " + (f"may fit {text!r}." if text.strip() else
                 "in the collection.") + f" {everything}"]  # fmt: skip
        if unmatched:
            lines.append(f"Words that fit none of them: {', '.join(unmatched)}. Perhaps another "
                         "fund is meant, one that is not in the collection.")  # fmt: skip
        with_prospectus = {i for c in self.corpus if c.doc_type == "prospectus" for i in c.isins}
        for r in rows:
            values = self.fields.get(r.isin, {})
            kind = self.asset_classes.get(r.isin, "")
            lines.append(
                f"- {r.isin} | {r.name}" + (f" | {kind} fund" if kind else "")
                + f" | {values.get('distribution', '?')} | index: "
                + f"{values.get('benchmark_index', '?')} | documents: KID"
                + (", prospectus" if r.isin in with_prospectus else "")
            )  # fmt: skip
        return "\n".join(lines)

    def _rows_for(self, text: str) -> tuple[list[ShareClass], list[str]]:
        """(funds that fit, words that fit none of them). Known names first; otherwise, or
        if words are left over ("S&P 500 tech sector"), also the funds that share the most
        words with the text, allowing for typing mistakes ("nasdak")."""
        match = self.matcher.match(text)
        rows = dict.fromkeys(i for m in match.mentions for i in m.isins)
        words_of = {r.isin: self._name_words(r) for r in self.funds.rows}
        # A provider's name selects, it does not score: "Vanguard NASDAQ 100" must not find
        # every Vanguard fund.
        issuers = issuers_in(text, self.funds)
        its_words = {w for i in issuers for name in issuer_names(i) for w in name}
        wanted = [w for w in _words(text) if w not in its_words]
        if issuers and not wanted and not rows:  # only the provider: all its funds
            return [r for r in self.funds.rows if r.issuer in issuers], []
        if not rows or [w for w in _words(match.rest) if w not in its_words]:
            scores = {i: sum(_fits(w, words) for w in wanted) for i, words in words_of.items()
                      if not issuers or self.funds.by_isin[i].issuer in issuers}  # fmt: skip
            best = max(scores.values(), default=0)
            rows |= dict.fromkeys(i for i, score in scores.items() if best and score == best)
        unmatched = [w for w in wanted if not any(_fits(w, words_of[i]) for i in rows)]
        return [self.funds.by_isin[i] for i in rows], unmatched

    def _of_other_providers(self, text: str) -> str:
        """For "Vanguard NASDAQ 100", if Vanguard has none here: who has one?"""
        its_words = {w for i in issuers_in(text, self.funds) for n in issuer_names(i) for w in n}
        rest = " ".join(w for w in _words(text) if w not in its_words)
        if not its_words or not rest:
            return ""
        rows, unmatched = self._rows_for(rest)
        return "" if unmatched else "; ".join(f"{r.name} ({r.isin})" for r in rows[:5])

    def _name_words(self, row: ShareClass) -> set[str]:
        index = self.fields.get(row.isin, {}).get("benchmark_index", "")
        kind = self.asset_classes.get(row.isin, "")
        # Without the provider: "shares" in a question would pass for a misspelt "iShares".
        provider = {w for name in issuer_names(row.issuer) for w in name}
        return set(_words(f"{row.fund} {index} {kind}")) - provider

    # --- tool 2: look up fields -----------------------------------------------------------

    def look_up_fields(
        self, fields: list[str], isins: list[str] | None = None, where: list[dict] | None = None,
        sort_by: str | None = None, descending: bool = False,
    ) -> str:  # fmt: skip
        """Exact values from the KIDs as a table: chosen columns, filtered and sorted."""
        columns = list(dict.fromkeys(fields))
        conditions = where or []
        for name in [*columns, *(c.get("field") for c in conditions), *([sort_by] if sort_by else [])]:
            if name not in (known := _FIELDS + _FROM_LIST):
                raise ToolError(f"Unknown field {name!r}. Fields: {', '.join(known)}")
        columns += [sort_by] if sort_by and sort_by not in columns else []
        if any(c.endswith("_amount") or c.startswith("total_costs_") for c in columns):
            # "180" means nothing without "of 10,000 USD": always add both.
            columns += [c for c in ("example_amount", "currency") if c not in columns]
        at_rhp = [c for c in columns if c in _AT_RHP]
        if at_rhp and "rhp_years" not in columns:
            columns.append("rhp_years")
        rows = [(r, self._values(r.isin)) for r in self._known(isins)]
        for c in conditions:
            rows = [(r, v) for r, v in rows if self._holds(v.get(c["field"]), c)]
        if sort_by:  # funds without the value go last, whatever the direction
            known = [x for x in rows if x[1].get(sort_by) is not None]
            known.sort(key=lambda x: x[1][sort_by], reverse=descending)
            rows = known + [x for x in rows if x[1].get(sort_by) is None]
        if not rows:
            return f"No share class meets these conditions ({len(self._known(isins))} checked)."
        # Values at the recommended holding period: one block of rows per period, so that
        # the table never ranks 30 days against 5 years. Sorting holds within a block.
        periods = sorted({v.get("rhp_years") or 0 for _, v in rows}) if at_rhp else []
        lines = [" | ".join(["fund", "ISIN", *columns, "source"])]
        for period in periods if len(periods) > 1 else [None]:
            block = [x for x in rows if period is None or (x[1].get("rhp_years") or 0) == period]
            if period is not None:
                lines.append(f"-- recommended holding period: {_duration(period)}; "
                             f"{len(block)} share class(es) --")  # fmt: skip
            for r, values in block:
                shown = [_cell(c, values.get(c)) for c in columns]
                lines.append(" | ".join([r.name, r.isin, *shown, self._source(r.isin, columns)]))
        n = self._add_table("\n".join(lines), [r.isin for r, _ in rows], columns)
        checked = len(self._known(isins))
        title = f"[{n}] Values read from the KIDs by program code: {len(rows)} of the {checked} "
        out = [title + "share classes checked.", *lines]
        out += [f"{c}: {d}" for c in columns if (d := _meaning(c))]
        if len(periods) > 1:
            out.append(
                f"Attention: {', '.join(at_rhp)} cannot be compared between the blocks, because "
                "the money is invested for different times. Compare only within a block. To "
                "compare the costs of all funds use ongoing_costs_pct or "
                "annual_cost_impact_rhp_pct (per year); for scenarios use the 1y fields."
            )
        out += _short_holding([v for _, v in rows], columns)
        if "ongoing_costs_pct" in columns and len(rows) <= MAX_FUNDS:
            out += self._fee_conflicts([r.isin for r, _ in rows])
        return "\n".join(out)

    def _values(self, isin: str) -> dict:
        row = self.funds.by_isin[isin]
        kind = self.asset_classes.get(isin)
        return self.fields.get(isin, {}) | {"issuer": row.issuer, "asset_class": kind}

    def _holds(self, value, condition: dict) -> bool:
        op, target = condition.get("op", "="), condition.get("value")
        if op not in _OPERATORS:
            raise ToolError(f"Unknown op {op!r}. Use one of: {' '.join(_OPERATORS)}")
        if value is None:
            return False
        if isinstance(value, float) and op != "contains":
            try:
                target = float(target)
            except (TypeError, ValueError):
                raise ToolError(f"{condition['field']} is a number, not {target!r}.") from None
        elif op != "contains":
            value, target = str(value).lower(), str(target).lower()
        return _OPERATORS[op](value, target)

    def _source(self, isin: str, columns: list[str]) -> str:
        """Document, date and pages the values stand on, e.g. "KID 2026-09-03, p. 2, 3"."""
        sections = {_SECTION_OF_FIELD.get(c, "performance_scenarios") for c in columns
                    if c not in _FROM_LIST}  # fmt: skip
        found = [c for c in self.corpus if c.doc_type == "priips_kid" and c.isins == [isin]
                 and c.section_key in sections]  # fmt: skip
        if not found:
            return "fund list"
        pages = ", ".join(map(str, sorted({c.page_start for c in found})))
        return f"KID {found[0].doc_date or 'undated'}, p. {pages}"

    def _fee_conflicts(self, isins: list[str]) -> list[str]:
        """Does the prospectus give another yearly fee than the KID? Code can compare this
        every time; relying on Claude to think of it would be a gamble."""
        out = []
        for chunk in self.corpus:
            if not chunk.section_key.startswith("fund_expenses/"):
                continue
            row = re.search(r"- Unhedged [^:]+: ([\d.]+)%", chunk.text)
            for isin in set(chunk.isins) & set(isins):
                kid = self.fields.get(isin, {}).get("ongoing_costs_pct")
                hedged = "hedged" in self.funds.by_isin[isin].share_class.lower()
                if row and not hedged and kid is not None and float(row.group(1)) != kid:
                    out.append(f"Attention: the prospectus gives another yearly fee for {isin} "
                               f"than its KID ({kid:g}%):\n{self._show([chunk])}")  # fmt: skip
        return out

    # --- tool 3: read a section -----------------------------------------------------------

    def read_section(self, isin: str, document: str, section: str, part: int = 1) -> str:
        """One whole section of the fund's KID or prospectus, with its sub-sections."""
        self._known([isin])
        mine = [c for c in self.corpus
                if c.doc_type == self._doc_type(document) and isin in c.isins]  # fmt: skip
        if not mine:
            raise ToolError(f"There is no {document} for {isin} in the collection.")
        head = next((c for c in mine if c.section_key == section), None)
        if head is None:
            names = list(dict.fromkeys(c.section_key for c in mine))
            close = difflib.get_close_matches(section, names, 3)
            raise ToolError(f"Unknown section {section!r}. "
                            + (f"Did you mean: {', '.join(close)}? " if close else "")
                            + f"Sections: {', '.join(names)}")  # fmt: skip
        parts = _parts(mine, head)
        if not 1 <= part <= len(parts):
            raise ToolError(f"This section has {len(parts)} part(s); part {part} does not exist.")
        more = "" if len(parts) == 1 else (
            f" This is part {part} of {len(parts)}."
            + (" For a long section, search is usually quicker." if len(parts) > 3 else "")
        )  # fmt: skip
        return f"{head.section_title}.{more}\n\n" + self._show(parts[part - 1])

    # --- tool 4: search -------------------------------------------------------------------

    def search(self, query: str, isins: list[str] | None = None, document: str = "both") -> str:
        """The best passages for a query, for each fund, from one or both documents."""
        if not query.strip():
            raise ToolError("The query is empty.")
        if isins and len(isins) > MAX_FUNDS:
            raise ToolError(f"Search at most {MAX_FUNDS} funds at once; to compare many funds "
                            "use look_up_fields.")  # fmt: skip
        if isins:
            self._known(isins)
        types = None if document == "both" else [self._doc_type(document)]
        # A search in one document only may bring more of it.
        found = retrieve(query, self.retriever, self.corpus, k=5 if types is None else 8,
                         filters=Filters(isins=isins or None, doc_types=types))  # fmt: skip
        if not found.passages:
            return "Nothing found. Try other words, or the other document."
        return "\n\n".join(self._show(p.chunks) for p in found.passages)

    # --- shared helpers -------------------------------------------------------------------

    def _known(self, isins: list[str] | None) -> list[ShareClass]:
        if not isins:
            return list(self.funds.rows)
        unknown = [i for i in isins if i not in self.funds.by_isin]
        if unknown:
            raise ToolError(f"Not in the collection: {', '.join(unknown)}. Use find_funds to "
                            "get the ISIN.")  # fmt: skip
        return [self.funds.by_isin[i] for i in isins]

    @staticmethod
    def _doc_type(document: str) -> str:
        if document not in DOCUMENTS:
            raise ToolError("document must be 'kid' or 'prospectus'.")
        return DOCUMENTS[document]

    def _show(self, chunks: list[Chunk]) -> str:
        """Number the chunks and print them; text shown before is only pointed to.
        Chunks with identical text (the same paragraph in several KIDs) share a number."""
        groups: dict[str, list[Chunk]] = {}
        for c in chunks:
            groups.setdefault(" ".join(c.text.split()), []).append(c)
        blocks = []
        for text, same in groups.items():
            old = next((p for p in self.passages if " ".join(p.text.split()) == text), None)
            if old:
                new = [c for c in same if c not in old.chunks]
                old.chunks.extend(new)
                also = f"; the same text applies to {_who(new)}" if new else ""
                blocks.append(f"[{old.n}] was already shown above ({old.section_title}){also}.")
                continue
            passage = Passage(n=len(self.passages) + 1, chunks=same)
            self.passages.append(passage)
            blocks.append(f"[{passage.n}] {passage.section_title}{self._where(same[0])}\nSource: {passage.source}\n"
                          f"Applies to: {_who(same)}\n{passage.text}")  # fmt: skip
        return "\n\n".join(blocks)

    def _where(self, chunk: Chunk) -> str:
        """For long sections: which part this is, so that Claude can read on from here."""
        if chunk.doc_type not in DOCUMENTS.values():
            return ""
        mine = [c for c in self.corpus if c.doc_id == chunk.doc_id and chunk.isins[0] in c.isins]
        parts = _parts(mine, chunk)
        if len(parts) == 1:
            return ""
        part = next(n for n, chunks in enumerate(parts, 1) if chunk in chunks)
        return f" (section {chunk.section_key}, part {part} of {len(parts)})"

    def _add_table(self, text: str, isins: list[str], columns: list[str]) -> int:
        """Keep a look-up result as a numbered source, like any passage."""
        n = len(self.passages) + 1
        self.passages.append(Passage(n=n, chunks=[Chunk(
            chunk_id=f"fields:{n}", doc_id="fields", doc_type="kid_fields", issuer="",
            isins=isins, fund_name=f"{len(isins)} share class(es)",
            doc_title="values from the KIDs, documents and pages in the table", doc_date=None,
            section_key="fields", section_path=["Fields table", ", ".join(columns)],
            page_start=1, page_end=1, piece=0, header="", text=text,
        )]))  # fmt: skip
        return n


def _duration(years: float) -> str:
    """5.0 -> "5 years", 0.0822 -> "30 days"."""
    if not years:
        return "not stated"
    if years >= 1:
        return f"{years:g} year" + ("s" if years != 1 else "")
    days = round(years * 365)
    return f"{days} day" + ("s" if days != 1 else "")


def _cell(column: str, value) -> str:
    if value is None:
        return "not stated"
    if column == "rhp_years" and value < 1:
        return _duration(value)
    return f"{value:g}" if isinstance(value, float) else str(value)


def _short_holding(values: list[dict], columns: list[str]) -> list[str]:
    """Funds meant to be held for less than a year state other things than the rest."""
    short = sorted({v["rhp_years"] for v in values if v.get("rhp_years") and v["rhp_years"] < 1})
    if not short:
        return []
    out, periods = [], ", ".join(map(_duration, short))
    if any("_1y_" in c or c.endswith("_1y") or "cost_impact" in c for c in columns):
        out.append(f"Funds with a recommended holding period below 1 year ({periods}): their KIDs "
                   "give no values after 1 year and no annual cost impact.")  # fmt: skip
    if any(c.endswith("_rhp_return_pct") for c in columns):
        out.append(f"For a holding period of {periods}, the return is the one for that whole "
                   "period, not a yearly average, as the amounts show.")  # fmt: skip
    return out


_IGNORED = {"the", "a", "of", "etf", "etfs", "fund", "funds", "ucits", "index", "and",
            "usd", "eur", "acc", "accu", "dist"}  # fmt: skip


def _words(text: str) -> list[str]:
    """The words that tell funds apart."""
    return [w for w in re.findall(r"[a-z0-9&]+", text.lower()) if w not in _IGNORED]


def _fits(word: str, words: set[str]) -> bool:
    """Is the word among them: exactly, as a short form ("tech"), or nearly ("nasdak")?"""
    if word in words:
        return True
    if len(word) < 4:
        return False
    short = any(x.startswith(word) or (len(x) > 3 and word.startswith(x)) for x in words)
    return short or bool(difflib.get_close_matches(word, words, 1, 0.8))


def _parts(chunks: list[Chunk], head: Chunk) -> list[list[Chunk]]:
    """The section of `head` with its sub-sections, in portions Claude can read at once.
    Pages about one fund come first, then the text that applies to every fund."""
    depth = len(head.section_path)
    section = [c for c in chunks if c.section_path[:depth] == head.section_path]
    section.sort(key=lambda c: c.scope == "umbrella")
    parts: list[list[Chunk]] = [[]]
    for c in section:
        if parts[-1] and sum(len(x.text) for x in [*parts[-1], c]) > SECTION_LIMIT:
            parts.append([])
        parts[-1].append(c)
    return parts


def _who(chunks: list[Chunk]) -> str:
    return "; ".join(dict.fromkeys(f"{c.fund_name} ({', '.join(c.isins)})" for c in chunks))


def _meaning(column: str) -> str:
    """What a field means, for Claude: the description in extract/schema.py, or a rule."""
    if column in _FROM_LIST:
        return "from our own fund list, not from the documents"
    described = KidFields.model_fields[column].description
    if described:
        return described
    if column.endswith(("_1y_amount", "_rhp_amount")):
        period = "1 year" if "_1y_" in column else "the recommended holding period"
        return f"money left of example_amount (usually 10000) after {period}, in the fund's currency"
    if column.startswith("annual_cost_impact"):
        return "percent of return lost to all costs per year"
    if column.endswith("_rhp_return_pct"):
        return "average return per year in percent over the recommended holding period"
    return ""


# --- what Claude is told about the tools -----------------------------------------------------


def tool_definitions(corpus: list[Chunk]) -> list[dict]:
    """The descriptions Claude chooses by. They matter as much as the code: a vague
    description means the wrong tool gets picked."""

    def sections(doc_type: str) -> str:
        keys = (c.section_key.split("/")[0] for c in corpus if c.doc_type == doc_type)
        return ", ".join(dict.fromkeys(keys))

    isins = {"type": "array", "items": {"type": "string"}}
    a_field = {"type": "string", "enum": [*_FIELDS, *_FROM_LIST]}
    return [
        {
            "name": "find_funds",
            "description": (
                "Find the funds (share classes) that fit a name as a person typed it: partial "
                "names, typing mistakes, or a description such as 'emerging markets' or "
                "'government bond'. Returns every candidate with its ISIN, so you can see when "
                "a name fits several funds. The other tools need the ISIN. An empty text lists "
                "all funds."
            ),
            "input_schema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
        {
            "name": "look_up_fields",
            "description": (
                "Exact values from the KIDs of ALL funds as a table, which you can filter and "
                "sort: risk class (sri), recommended holding period (rhp_years), costs, "
                "scenario amounts and returns, currency, distribution policy, index, provider "
                "(issuer). The only "
                "reliable way to answer 'which fund is the cheapest / riskiest / ...', to count "
                "funds or to compare them; a text search sees only a few funds. Leave isins out "
                "to cover all funds. 1y = exit after one year, rhp = after the recommended "
                "holding period, which differs between funds from 1 day to several years: to "
                "compare funds use yearly or 1y fields. "
                "ongoing_costs_pct is the yearly fee without transaction costs."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "fields": {"type": "array", "items": a_field},
                    "isins": isins,
                    "where": {
                        "type": "array",
                        "description": "conditions that must all hold",
                        "items": {
                            "type": "object",
                            "properties": {
                                "field": a_field,
                                "op": {"type": "string", "enum": list(_OPERATORS)},
                                "value": {"type": ["string", "number"]},
                            },
                            "required": ["field", "op", "value"],
                        },
                    },
                    "sort_by": a_field,
                    "descending": {"type": "boolean"},
                },
                "required": ["fields"],
            },
        },
        {
            "name": "read_section",
            "description": (
                "Open one whole section of a fund's document, including its sub-sections. Use "
                "it when you know where the answer stands, and whenever a text refers to "
                "another section ('see What are the costs?'). "
                f"KID sections: {sections('priips_kid')}. "
                f"Prospectus sections: {sections('prospectus')}. "
                "Long sections come in parts."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "isin": {"type": "string"},
                    "document": {"type": "string", "enum": list(DOCUMENTS)},
                    "section": {"type": "string"},
                    "part": {"type": "integer"},
                },
                "required": ["isin", "document", "section"],
            },
        },
        {
            "name": "search",
            "description": (
                "Search the documents by words and by meaning; returns the best few passages. "
                "Good for explanations, rules and details, above all in the long prospectus. "
                "Describe what you look for in the words the document would use ('securities "
                "lending agent fee'), without the fund's name. Give isins whenever the question "
                "is about certain funds. If the passages do not answer the question, search "
                "again with other words or in the other document."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "isins": isins,
                    "document": {"type": "string", "enum": [*DOCUMENTS, "both"]},
                },
                "required": ["query"],
            },
        },
    ]
