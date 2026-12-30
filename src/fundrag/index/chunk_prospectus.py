"""Cut a parsed prospectus into chunks, and mark each with the funds it applies to.

This is where the fund hierarchy (funds.py) earns its keep. An umbrella prospectus
mixes two kinds of text:

- **a fund's own subsection** (its description in "FUND DESCRIPTIONS", its sustainability
  annex in SCHEDULE VIII): applies to that fund's share classes only;
- **everything else** (risk factors, fund expenses, dealing rules, taxation, ...):
  applies to every fund of the umbrella.

So each chunk gets `isins` = the share classes it applies to, and `scope` = "fund" or
"umbrella". A search filtered to one ISIN then finds that fund's description and the
umbrella-wide rules, and never another fund's description. Without this, a question
about Core MSCI World could be answered from the Core MSCI Europe description on the
same page, confidently and wrongly.

Only funds in your corpus (the fund table) are kept: the iShares III plc prospectus
describes 85 funds, of which 7 are yours. The descriptions of the other 78 are skipped,
so they cannot crowd the search. Umbrella-wide text is kept whole.

The fee table in "FUND EXPENSES" has rows for every fund. Its rows are taken out of the
umbrella-wide text and written as one small chunk per fund, so a fee can only be found
together with the fund it belongs to. Other umbrella-wide sections may still contain
tables with one row per fund; for those, the answer step is told to use only what is
stated for the fund asked about.

Pieces are cut at sentence ends, at most MAX_CHARS long, with one sentence of overlap,
as for long KID sections; every piece keeps the pages it spans.
"""

from __future__ import annotations

import re

from fundrag.funds import Funds
from fundrag.index.chunk import MAX_CHARS, Chunk
from fundrag.parse.prospectus import Line, ParsedProspectus, ProspectusSection, slug

CHUNKER_VERSION = "prospectus-chunks-2"
SKIP_KEYS = {"cover", "directory"}  # list of funds on the cover; names and addresses
MIN_CHARS = 40  # drop scraps such as a lone heading left at the end of a section
_SENTENCE_END = re.compile(r"[.:;!?)]\s*$")


def split_lines(lines: list[Line], max_chars: int = MAX_CHARS) -> list[tuple[str, int, int]]:
    """Pieces of at most max_chars, cut at sentence ends: (text, first page, last page)."""
    sentences: list[list[Line]] = []
    current: list[Line] = []
    for line in lines:
        current.append(line)
        if _SENTENCE_END.search(line.text):
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)

    def size(group: list[list[Line]]) -> int:
        return sum(len(line.text) + 1 for s in group for line in s)

    pieces: list[list[list[Line]]] = [[]]
    for sentence in sentences:
        piece = pieces[-1]
        if piece and size(piece + [sentence]) > max_chars:
            overlap = piece[-1] if size([piece[-1]]) < max_chars // 3 else None
            pieces.append([overlap] if overlap else [])
        pieces[-1].append(sentence)
    out = []
    for piece in pieces:
        flat = [line for s in piece for line in s]
        if flat:
            text = "\n".join(line.text for line in flat)
            # A single sentence longer than max_chars (e.g. a long table) is cut by length.
            for start in range(0, len(text), max_chars):
                out.append((text[start : start + max_chars], flat[0].page, flat[-1].page))
    return out


def _squash(text: str) -> str:
    return "".join(text.split())


def fee_sections(doc: ParsedProspectus) -> list[ProspectusSection]:
    """One small section per fund, written from its rows in the fee table."""
    expenses = next((s for s in doc.sections if s.key == "fund_expenses"), None)
    if not expenses or not doc.fees:
        return []
    # The footnote that explains the asterisk: "* For the current TER charged on ..."
    note: list[str] = []
    for line in expenses.lines:
        if note or line.text.startswith("* "):
            note.append(line.text)
            if line.text.endswith("."):
                break
    out = []
    for fund in dict.fromkeys(f.fund for f in doc.fees):
        rows = [f for f in doc.fees if f.fund == fund]
        texts = [f"Total Expense Ratio (TER, the yearly fee) of {fund}, by share class:"]
        texts += [f"- {f.share_classes}: {f.ter}" for f in rows]
        if any("*" in f.ter for f in rows):
            texts += note
        pages = [f.page for f in rows]
        lines = [Line(page=pages[0], text=t) for t in texts]
        lines[-1].page = pages[-1]
        out.append(ProspectusSection(
            key=f"fund_expenses/{slug(fund)}", level=2, parent="fund_expenses",
            title=f"Fee table: {fund}", fund=fund, page_start=pages[0], page_end=pages[-1],
            lines=lines,
        ))  # fmt: skip
    return out


def without_fee_rows(section: ProspectusSection, doc: ParsedProspectus) -> ProspectusSection:
    """FUND EXPENSES without the lines that came from the fee table."""
    first, last = doc.fees[0].page, doc.fees[-1].page
    # Spaces are ignored; a long name may be broken over two lines, hence "part of".
    names = " ".join({_squash(f.fund) for f in doc.fees})
    values = {_squash(f.share_classes + f.ter) for f in doc.fees}

    def from_table(line: Line) -> bool:
        if not first <= line.page <= last:
            return False
        text = _squash(line.text)
        value = next((v for v in values if text.endswith(v)), "")
        name = text.removesuffix(value)  # what stands before the value, if anything
        return text == "FundFund/ShareClassesTER" or (
            name in names and (bool(value) or len(name) > 3)
        )

    return section.model_copy(update={"lines": [x for x in section.lines if not from_table(x)]})


def chunk_prospectus(
    doc: ParsedProspectus, funds: Funds, max_chars: int = MAX_CHARS
) -> list[Chunk]:
    umbrella_isins = funds.isins("umbrella", doc.umbrella)
    if not umbrella_isins:
        return []  # none of your funds is in this umbrella
    ours = {r.fund for r in funds.rows if r.umbrella == doc.umbrella}
    titles = {s.key: s.title for s in doc.sections}
    when = doc.doc_date.isoformat() if doc.doc_date else "undated"
    sections = [without_fee_rows(s, doc) if s.key == "fund_expenses" and doc.fees else s
                for s in doc.sections] + fee_sections(doc)  # fmt: skip
    chunks = []
    for s in sections:
        if s.key in SKIP_KEYS or not s.lines:
            continue
        if s.fund:  # a fund's own subsection
            if s.fund not in ours:
                continue
            isins, scope = funds.isins("fund", s.fund), "fund"
            applies = f"{s.fund} ({', '.join(isins)})"
        else:
            isins, scope = umbrella_isins, "umbrella"
            applies = f"every fund of {doc.umbrella} (in this corpus: {len(isins)} funds)"
        path = [titles[s.parent], s.title] if s.parent else [s.title]
        pieces = [p for p in split_lines(s.lines, max_chars) if len(p[0].strip()) >= MIN_CHARS]
        for n, (text, first, last) in enumerate(pieces):
            pages = f"p. {first}" if first == last else f"pp. {first}-{last}"
            part = f", part {n + 1} of {len(pieces)}" if len(pieces) > 1 else ""
            header = (f"Document: {doc.umbrella} prospectus ({when})\n"
                      f"Applies to: {applies}\n"
                      f"Section: {' > '.join(path)} ({pages}{part})")  # fmt: skip
            chunks.append(Chunk(
                chunk_id=f"{doc.doc_id}:{s.key}:{n}", doc_id=doc.doc_id, doc_type=doc.doc_type,
                issuer=doc.issuer, isins=isins, scope=scope,
                fund_name=s.fund if s.fund else doc.umbrella, doc_date=doc.doc_date,
                doc_title=f"{doc.umbrella} prospectus",
                section_key=s.key, section_path=path, page_start=first, page_end=last,
                piece=n, header=header, text=text, chunker_version=CHUNKER_VERSION,
            ))  # fmt: skip
    return chunks
