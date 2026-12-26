"""Documents added by hand: a small register for everything that is not a KID.

The KIDs have their own register, the manifest (`data/manifest.jsonl`, collect/
manifest.py), which assumes one ISIN per document. A prospectus belongs to an umbrella,
so it is registered here, with a **scope** (the level of the fund hierarchy it belongs
to, and the name at that level) instead of an ISIN:

    {"doc_id": "3f1c...", "doc_type": "prospectus", "issuer": "iShares",
     "scope_level": "umbrella", "scope_name": "iShares III plc", "doc_date": "2026-11-30",
     "source": "https://www.ishares.com/...", "path": "raw/ishares/umbrella_ishares_iii_plc/..."}

This register is deliberately simple (one JSON line per document). The plan, following
the architecture review, is to give the manifest the same scope field and merge the two
when the next document type (past performance) arrives; until then two registers exist.

As with the KIDs, the doc_id is the first 16 characters of the file's SHA-256, so the
same PDF added twice is recognised, and the original file is copied (never moved) into
`data/raw/`, out of git.
"""

from __future__ import annotations

import shutil
from datetime import UTC, date, datetime
from pathlib import Path

from pydantic import BaseModel

from fundrag import config
from fundrag.collect.manifest import sha256_of
from fundrag.funds import Level
from fundrag.parse.prospectus import ParsedProspectus, slug


class DocumentRecord(BaseModel):
    doc_id: str
    sha256: str
    doc_type: str  # "prospectus"; later "past_performance", "factsheet", ...
    issuer: str
    scope_level: Level  # e.g. "umbrella"
    scope_name: str  # e.g. "iShares III plc"
    language: str
    doc_date: date | None
    source: str  # where it came from: a URL, or "added by hand"
    path: str  # relative to the data folder
    added_at: datetime


def register_path() -> Path:
    return config.DATA_DIR / "documents.jsonl"


def load(path: Path | None = None) -> list[DocumentRecord]:
    path = path or register_path()
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [DocumentRecord.model_validate_json(line) for line in fh if line.strip()]


def add(
    pdf: Path, *, doc_type: str, issuer: str, scope_level: Level, scope_name: str,
    doc_date: date | None, source: str, language: str = "en", path: Path | None = None,
) -> tuple[DocumentRecord, bool]:  # fmt: skip
    """Copy the PDF into data/raw/ and register it. Returns (record, newly_added)."""
    digest = sha256_of(pdf)
    for record in load(path):
        if record.sha256 == digest:
            return record, False  # the same file was added before
    doc_id = digest[:16]
    dated = doc_date.isoformat() if doc_date else "undated"
    rel = (Path("raw") / issuer.lower() / f"{scope_level}_{slug(scope_name)}"
           / f"{doc_type}_{language}_{dated}_{doc_id}.pdf")  # fmt: skip
    target = config.DATA_DIR / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pdf, target)
    record = DocumentRecord(
        doc_id=doc_id, sha256=digest, doc_type=doc_type, issuer=issuer,
        scope_level=scope_level, scope_name=scope_name, language=language, doc_date=doc_date,
        source=source, path=rel.as_posix(), added_at=datetime.now(UTC),
    )  # fmt: skip
    path = path or register_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(record.model_dump_json() + "\n")
    return record, True


# --- parsed prospectuses -----------------------------------------------------------------


def prospectus_dir() -> Path:
    return config.PROCESSED_DIR / "prospectus"


def save_parsed(doc: ParsedProspectus) -> Path:
    from fundrag.parse.prospectus import to_markdown

    out = prospectus_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{doc.doc_id}.json").write_text(doc.model_dump_json(), encoding="utf-8")
    (out / f"{doc.doc_id}.md").write_text(to_markdown(doc), encoding="utf-8")
    return out / f"{doc.doc_id}.json"


def latest_prospectuses(directory: Path | None = None) -> list[ParsedProspectus]:
    """The newest parsed prospectus of each umbrella."""
    directory = directory or prospectus_dir()
    if not directory.exists():
        return []
    newest: dict[str, ParsedProspectus] = {}
    for f in sorted(directory.glob("*.json")):
        doc = ParsedProspectus.model_validate_json(f.read_text(encoding="utf-8"))
        old = newest.get(doc.umbrella)
        if old is None or (doc.doc_date or date.min) > (old.doc_date or date.min):
            newest[doc.umbrella] = doc
    return list(newest.values())
