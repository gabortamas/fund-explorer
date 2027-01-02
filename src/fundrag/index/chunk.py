"""Cut every parsed KID into chunks: the pieces of text that search will find and Claude
will read.

What is a chunk, and why not just use whole KIDs?
A question like "what are the ongoing costs of the MSCI World ETF?" is answered by a
few lines of one KID. If search returned whole 3-page KIDs, Claude would get a lot of
text that does not matter, and search itself would be blurry: a KID mentions costs,
risks and scenarios all at once. So we cut each KID into small, focused pieces.

How we cut: along the sections the parser already found (step 2).
Most KID sections are short (200-1,800 characters) and are about one thing, so each
becomes exactly one chunk. Only "Objectives" is long (3,300-4,700 characters); it is
split into pieces of at most MAX_CHARS, at sentence ends, and each piece repeats the
last sentence of the piece before it ("overlap"), so a thought that runs across the
cut is not lost.

Why every chunk carries a header with the fund's name:
The KIDs of one issuer are nearly identical. "What happens if BlackRock is unable to pay
out?" has the same 979 characters in all 24 KIDs, and the costs tables differ only in a
few numbers. The fund's name appears once, in the "Product" section. A chunk cut from
"Costs over time" alone would not say which fund it belongs to, neither to the search
nor to Claude. So every chunk starts with two lines:

    Fund: iShares Core MSCI World UCITS ETF, USD Accu (ISIN IE00B4L5Y983)
    Section: What are the costs? > Costs over time (KID p. 3)

Search runs over header + text, so asking about "MSCI World costs" can find this chunk.

Output: data/processed/chunks/kid_chunks.jsonl, one chunk per line, rebuilt from scratch
each time (it takes well under a second).
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from pydantic import BaseModel

from fundrag import config
from fundrag.collect import manifest
from fundrag.funds import Level
from fundrag.parse import pipeline
from fundrag.parse.names import read_names
from fundrag.parse.pipeline import ParsedDocument

CHUNKER_VERSION = "kid-chunks-3"
MAX_CHARS = 1800  # longest chunk text (header not counted); about 400 words. Just above the
# performance-scenarios section (up to 1,756 characters), so that table is never cut in two
# Half a table is worthless, so these are never cut, even if a little longer than that.
TABLE_KEYS = {"performance_scenarios", "costs_over_time", "composition_of_costs"}
SKIP_KEYS = {"preamble"}  # just the words "Key Information Document"

_INNER_END = re.compile(r"(?<=[a-z)%]\.)\s+(?=[A-Z])")
_SENTENCE_END = re.compile(r"[.:;!?)]\s*$")


class Chunk(BaseModel):
    """One searchable piece of one document.

    The fields are deliberately general, not KID-specific: past-performance documents,
    prospectuses and factsheets will produce the same kind of record (see README, "Data
    sources"). Only the chunker that cuts them will differ.

    Which funds a chunk is about is recorded per chunk, as a list of share classes
    (ISINs), with the level of the fund hierarchy it belongs to (funds.py). A KID chunk
    is about one share class. A prospectus chunk on general rules will be about every
    share class in the umbrella, one on a single fund about that fund's share classes.
    """

    chunk_id: str  # "<doc_id>:<section key>:<piece number>", e.g. "acd9a5e2e1eda57d:costs:0"
    doc_id: str  # which document version (see the manifest)
    doc_type: str  # "priips_kid" today; later e.g. "prospectus", "factsheet"
    issuer: str  # e.g. "iShares"
    isins: list[str]  # the share classes this text applies to (one for a KID)
    scope: Level = "share_class"  # the level it is attached to: share_class, fund, umbrella
    fund_name: str  # who it is about, for people: "iShares Core MSCI World UCITS ETF, USD Accu"
    doc_title: str | None = None  # how to cite the document, e.g. "iShares III plc prospectus"
    doc_date: date | None
    section_key: str  # e.g. "costs_over_time"
    # Headings from the top down, e.g. ["What are the costs?", "Costs over time"]
    section_path: list[str]
    page_start: int
    page_end: int
    piece: int  # 0 for the first (usually only) piece of a section
    header: str  # the two "Fund: ... / Section: ..." lines
    text: str  # the section text (or a piece of it), exactly as parsed
    chunker_version: str = CHUNKER_VERSION

    @property
    def section_title(self) -> str:
        return " > ".join(self.section_path)

    @property
    def search_text(self) -> str:
        """What the search indexes see: header and text together."""
        return f"{self.header}\n\n{self.text}"

    @property
    def citation(self) -> str:
        pages = f"p. {self.page_start}" if self.page_start == self.page_end else (
            f"pp. {self.page_start}-{self.page_end}"
        )
        if self.doc_title:
            return f"{self.doc_title} ({self.doc_date or 'undated'}), {pages}"
        kind = {"priips_kid": "KID"}.get(self.doc_type, self.doc_type)
        about = self.isins[0] if self.scope == "share_class" else self.fund_name
        return f"{kind} {about} ({self.doc_date or 'undated'}), {pages}"


def fund_name(doc: ParsedDocument) -> str:
    """Fund and share class as the KID itself names them, from the "Product" section."""
    product = doc.section("product")
    text = " ".join(product.text.split()) if product else ""
    names = read_names(text, doc.isin)
    if not names.fund:
        return f"Fund with ISIN {doc.isin}"  # unusual wording: fall back to the ISIN
    return f"{names.fund}, {names.share_class}" if names.share_class else names.fund


def split_text(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Split a long text into pieces of at most max_chars, cutting only at sentence ends.

    pdfplumber gives one line per printed line, and sentences run across lines. So we
    first glue lines into sentences (a sentence ends at a line ending with ".", ":"...),
    then fill pieces with whole sentences. Each new piece starts with the last sentence
    of the previous one (the overlap), unless that sentence alone is very long.
    """
    if len(text) <= max_chars:
        return [text]

    sentences: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        current.append(line)
        if _SENTENCE_END.search(line):
            sentences.append("\n".join(current))
            current = []
    if current:
        sentences.append("\n".join(current))
    # Xtrackers writes one long paragraph in which no line ends with a full stop. Then cut
    # at the full stops inside the lines.
    sentences = [part for s in sentences
                 for part in (_INNER_END.split(s) if len(s) > max_chars else [s])]  # fmt: skip

    pieces: list[list[str]] = [[]]
    for sentence in sentences:
        piece = pieces[-1]
        if piece and len("\n".join(piece + [sentence])) > max_chars:
            overlap = piece[-1] if len(piece[-1]) < max_chars // 3 else None
            pieces.append([overlap] if overlap else [])
            piece = pieces[-1]
        piece.append(sentence)
    return ["\n".join(p) for p in pieces if p]


def chunk_document(doc: ParsedDocument, max_chars: int = MAX_CHARS) -> list[Chunk]:
    """All chunks of one parsed KID, in the order of the document."""
    name = fund_name(doc)
    titles = {s.key: s.title for s in doc.sections}
    chunks = []
    for s in doc.sections:
        if s.key in SKIP_KEYS or not s.text.strip():
            continue  # e.g. "What are the risks...?" has no text of its own, only sub-parts
        path = [titles[s.parent], s.title] if s.parent in titles else [s.title]
        title = " > ".join(path)
        pieces = [s.text] if s.key in TABLE_KEYS else split_text(s.text, max_chars)
        for n, piece in enumerate(pieces):
            pages = f"p. {s.page_start}" if s.page_start == s.page_end else (
                f"pp. {s.page_start}-{s.page_end}"
            )
            more = f", part {n + 1}" if len(pieces) > 1 else ""
            header = f"Fund: {name} (ISIN {doc.isin})\nSection: {title} (KID {pages}{more})"
            chunks.append(Chunk(
                chunk_id=f"{doc.doc_id}:{s.key}:{n}",
                doc_id=doc.doc_id,
                doc_type=doc.doc_type,
                issuer=doc.issuer,
                isins=[doc.isin],
                scope="share_class",
                fund_name=name,
                doc_date=doc.doc_date,
                section_key=s.key,
                section_path=path,
                page_start=s.page_start,
                page_end=s.page_end,
                piece=n,
                header=header,
                text=piece,
            ))  # fmt: skip
    return chunks


# ---------------------------------------------------------------------------
# The whole corpus


def chunks_path(out_dir: Path | None = None) -> Path:
    """All chunks of all document types (KIDs and prospectuses) in one file."""
    return (out_dir or config.PROCESSED_DIR / "chunks") / "chunks.jsonl"


def chunk_all(out_dir: Path | None = None, kid_dir: Path | None = None) -> tuple[Path, list[Chunk]]:
    """Chunk the latest parsed KID of every ISIN and the latest prospectus of every
    umbrella, and write them all to one JSONL file."""
    from fundrag import documents, funds
    from fundrag.index.chunk_prospectus import chunk_prospectus

    chunks: list[Chunk] = []
    for _isin, record in sorted(manifest.latest_by_isin(manifest.load()).items()):
        try:
            doc = pipeline.load(record.doc_id, kid_dir)
        except FileNotFoundError:
            continue  # not parsed yet
        chunks.extend(chunk_document(doc))
    prospectuses = documents.latest_prospectuses()
    if prospectuses:
        table = funds.Funds.load()  # which of your funds each prospectus covers
        for prospectus in prospectuses:
            chunks.extend(chunk_prospectus(prospectus, table))
    path = chunks_path(out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(c.model_dump_json() + "\n")
    return path, chunks


def load_chunks(path: Path | None = None) -> list[Chunk]:
    path = path or chunks_path()
    with path.open(encoding="utf-8") as fh:
        return [Chunk.model_validate_json(line) for line in fh if line.strip()]
