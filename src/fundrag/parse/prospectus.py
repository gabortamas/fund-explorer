"""Parse an umbrella prospectus into sections, following the document's own structure.

A KID has sections the law prescribes, so its parser looks for fixed headings. A
prospectus has no prescribed list, but it has a table of contents. The iShares III plc
prospectus (702 pages, about 2.6 million characters, 175 times a KID) is built like this:

    pages 1-303     the prospectus proper: about 30 top-level sections listed in the
                    table of contents, e.g. "RISK FACTORS ........ 160"
      inside "FUND DESCRIPTIONS" (pp. 36-146): one subsection per fund, a line with
                    the fund's name followed by "Investment Objective", "Investment
                    Policy", "Benchmark Index"
    pages 304-702   SCHEDULE VIII: the sustainability (SFDR) annexes, one per fund
                    that has one, each starting with "Product name: <fund>"

So the parser:
1. reads the table of contents (title + page) from the first pages;
2. finds each title as a heading line on (or just after) its listed page, and cuts the
   text into top-level sections there;
3. splits "FUND DESCRIPTIONS" at fund-name lines followed by "Investment Objective",
   and SCHEDULE VIII at "Product name:" lines, and marks those subsections with the
   fund they describe.

Which funds each piece applies to is decided later, by the chunker, using the fund
table (funds.py): a fund's own subsection applies to that fund's share classes;
everything else applies to every fund of the umbrella.

Every line keeps its page number, so every chunk can cite its pages.

Known limits: subsections inside the other top-level sections (e.g. the many headed
paragraphs in "RISK FACTORS") are not detected; those long sections are cut into pieces
at sentence ends. Tables come out as lines of text, one row per line, as in the KIDs.

One table is important enough to be read as a table: the fees in "FUND EXPENSES", one or
more rows per fund. As plain text, a fee line can stand *above* the name of its fund, so
Claude could quote another fund's fee. `read_fees` therefore uses the table's cells
(pdfplumber finds them from the ruled lines on the page) and keeps each fee with its fund.
"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime
from pathlib import Path

from pydantic import BaseModel

PARSER_VERSION = "prospectus-sections-2"

# "RISK FACTORS ........................ 160"
_TOC_LINE = re.compile(r"^(?P<title>[A-Z][A-Z0-9 ,'’&()/\-]+?)\s*\.{3,}\s*(?P<page>\d{1,4})\s*$")
# Footer lines: the page number, and BlackRock's document code "NM1126U-6155415-7/702"
_FOOTER = re.compile(r"^(\d{1,4}|NM\d+U-\d+-\d+/\d+)$")
_DATED = re.compile(r"Dated\s+(\d{1,2})\s+([A-Z][a-z]+)\s+(\d{4})")
_MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"], start=1)}  # fmt: skip


class Line(BaseModel):
    page: int  # 1-based
    text: str


class ProspectusSection(BaseModel):
    key: str  # e.g. "risk_factors", "fund_descriptions/ishares_core_msci_world_ucits_etf"
    level: int  # 1 = from the table of contents, 2 = a fund's subsection
    parent: str | None
    title: str  # as printed
    fund: str | None = None  # the fund a level-2 subsection describes
    page_start: int
    page_end: int
    lines: list[Line]  # body, each line with its page

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)


class Fee(BaseModel):
    """One row of the fee table in "FUND EXPENSES"."""

    fund: str
    share_classes: str  # e.g. "Unhedged Share Classes"
    ter: str  # total expense ratio as printed: "0.20%" or "Up to 1.00%*"
    page: int


class ParsedProspectus(BaseModel):
    doc_id: str
    doc_type: str = "prospectus"
    issuer: str
    umbrella: str  # e.g. "iShares III plc": the document's scope
    language: str
    doc_date: date | None
    source: str
    raw_path: str
    parser_version: str
    parsed_at: datetime
    n_pages: int
    n_chars: int
    contents: list[tuple[str, int]]  # the table of contents as read: (title, page)
    sections: list[ProspectusSection]
    fees: list[Fee] = []
    problems: list[str]

    def funds_described(self) -> list[str]:
        return [s.fund for s in self.sections if s.fund and s.parent == "fund_descriptions"]


# ---------------------------------------------------------------------------


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def document_date(pages: list[str]) -> date | None:
    """'Dated 30 November 2026' on the cover."""
    for page in pages[:3]:
        m = _DATED.search(" ".join(page.split()))
        if m and m.group(2) in _MONTHS:
            return date(int(m.group(3)), _MONTHS[m.group(2)], int(m.group(1)))
    return None


def clean_lines(pages: list[str]) -> list[Line]:
    """All lines of the document, with their page numbers, without footers."""
    out = []
    for n, page in enumerate(pages, start=1):
        for raw in page.splitlines():
            text = raw.strip()
            if text and not _FOOTER.match(text):
                out.append(Line(page=n, text=text))
    return out


def read_contents(pages: list[str], max_pages: int = 12) -> list[tuple[str, int]]:
    """The table of contents: [(title, page), ...], from the first pages."""
    entries = []
    for page in pages[:max_pages]:
        for raw in page.splitlines():
            m = _TOC_LINE.match(raw.strip())
            if m:
                entries.append((m.group("title").strip(), int(m.group("page"))))
    return entries


def _find_headings(lines: list[Line], contents: list[tuple[str, int]], problems: list[str]):
    """Index in `lines` where each contents entry starts, in document order."""
    found = []
    start = 0
    for title, page in contents:
        hit = next((i for i in range(start, len(lines))
                    if lines[i].text == title and page - 1 <= lines[i].page <= page + 2),
                   None)  # fmt: skip
        if hit is None:
            problems.append(f"heading {title!r} (contents: p. {page}) not found")
            continue
        found.append((hit, title))
        start = hit + 1
    return found


def _section(key, level, parent, title, body: list[Line], fund=None, first_page=None):
    pages = [line.page for line in body] or [first_page or 0]
    return ProspectusSection(key=key, level=level, parent=parent, title=title, fund=fund,
                             page_start=min(pages), page_end=max(pages), lines=body)  # fmt: skip


def _split_funds(
    parent_key: str, title: str, body: list[Line], is_start
) -> list[ProspectusSection]:
    """Cut a section at fund boundaries; `is_start(i)` returns the fund name or None."""
    starts = [(i, name) for i in range(len(body)) if (name := is_start(i))]
    if not starts:
        return [_section(parent_key, 1, None, title, body)]
    out = [_section(parent_key, 1, None, title, body[: starts[0][0]],
                    first_page=body[0].page if body else None)]  # fmt: skip
    for (i, name), nxt in zip(starts, [s[0] for s in starts[1:]] + [len(body)], strict=True):
        out.append(_section(f"{parent_key}/{slug(name)}", 2, parent_key, name, body[i + 1 : nxt],
                            fund=name))  # fmt: skip
    return out


def split_prospectus(
    pages: list[str],
) -> tuple[list[tuple[str, int]], list[ProspectusSection], list[str]]:
    problems: list[str] = []
    contents = read_contents(pages)
    if not contents:
        problems.append("no table of contents found")
    lines = clean_lines(pages)
    headings = _find_headings(lines, contents, problems)
    sections = []
    if headings and headings[0][0] > 0:
        sections.append(_section("cover", 1, None, "Cover", lines[: headings[0][0]]))
    bounds = [h[0] for h in headings[1:]] + [len(lines)]
    for (i, title), end in zip(headings, bounds, strict=True):
        key, body = slug(title), lines[i + 1 : end]
        if key == "fund_descriptions":
            sections += _split_funds(key, title, body, lambda j, b=body: (
                b[j].text if j + 1 < len(b) and b[j + 1].text == "Investment Objective" else None))
        elif key == "schedule_viii":
            sections += _split_funds(key, title, body, lambda j, b=body: (
                b[j].text.removeprefix("Product name:").strip()
                if b[j].text.startswith("Product name:") else None))
        else:
            sections.append(_section(key, 1, None, title, body, first_page=lines[i].page))
    return contents, sections, problems


# --- the fee table ------------------------------------------------------------------------

Table = list[list[str | None]]  # rows of cells; None = an empty (merged) cell


def extract_tables(path: Path, first: int, last: int) -> list[tuple[int, Table]]:
    """The ruled tables on pages first..last of a PDF: [(page, rows), ...]."""
    import pdfplumber  # imported here: it is slow to load

    with pdfplumber.open(path) as pdf:
        return [(n, t) for n in range(first, min(last, len(pdf.pages)) + 1)
                for t in pdf.pages[n - 1].extract_tables()]  # fmt: skip


def read_fees(tables: list[tuple[int, Table]]) -> list[Fee]:
    """The rows "fund | share classes | TER". The fund is printed once, for all its rows."""
    fees = []
    fund = None
    for page, table in tables:
        header = [" ".join((c or "").split()) for c in table[0]] if table else []
        if len(header) != 3 or header[0] != "Fund" or header[2] != "TER":
            continue  # some other table
        for row in table[1:]:
            name, classes, ter = (" ".join((c or "").split()) for c in row)
            fund = name or fund  # empty: same fund as the row above, also across pages
            if fund and "%" in ter:
                fees.append(Fee(fund=fund, share_classes=classes, ter=ter, page=page))
    return fees


def parse_pages(
    pages: list[str], *, doc_id: str, issuer: str, umbrella: str, source: str,
    raw_path: str, language: str = "en", pdf: Path | None = None,
) -> ParsedProspectus:  # fmt: skip
    """`pdf` is needed only for the fee table, whose cells the page texts have lost."""
    contents, sections, problems = split_prospectus(pages)
    fees: list[Fee] = []
    expenses = next((s for s in sections if s.key == "fund_expenses"), None)
    if pdf and expenses:
        fees = read_fees(extract_tables(pdf, expenses.page_start, expenses.page_end))
    if pdf and not fees:
        problems.append("no fee table found in FUND EXPENSES")
    n_chars = sum(len(p) for p in pages)
    if n_chars < 20_000:
        problems.append(f"very little text ({n_chars} characters); scanned or broken PDF?")
    return ParsedProspectus(
        doc_id=doc_id, issuer=issuer, umbrella=umbrella, language=language,
        doc_date=document_date(pages), source=source, raw_path=raw_path,
        parser_version=PARSER_VERSION, parsed_at=datetime.now(UTC), n_pages=len(pages),
        n_chars=n_chars, contents=contents, sections=sections, fees=fees, problems=problems,
    )  # fmt: skip


def to_markdown(doc: ParsedProspectus) -> str:
    """Readable version (VS Code preview): headings, page ranges, text."""
    out = [f"<!-- generated by fundrag ({doc.parser_version}); do not edit -->",
           f"# Prospectus {doc.umbrella} ({doc.doc_date or 'undated'})", "",
           f"- doc_id: `{doc.doc_id}`  ", f"- source: {doc.source}  ",
           f"- pages: {doc.n_pages}, sections: {len(doc.sections)}  ", ""]  # fmt: skip
    if doc.problems:
        out += ["**Problems:**", *[f"- {p}" for p in doc.problems], ""]
    for s in doc.sections:
        hashes = "#" * (s.level + 1)
        out += [f"{hashes} {s.title} (pp. {s.page_start}-{s.page_end})", "", s.text, ""]
    return "\n".join(out)
