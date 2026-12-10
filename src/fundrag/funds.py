"""The fund hierarchy: issuer > umbrella > fund > share class.

What an investor buys is a **share class**, identified by its ISIN. Several share classes
can belong to one **fund** (same portfolio, different currency or dividend policy, e.g.
"USD Accu" and "USD Dist"). Irish and Luxembourg funds are **sub-funds** of an
**umbrella** company (e.g. "iShares III plc"), and the umbrella belongs to an **issuer**
(iShares, i.e. BlackRock).

Why this matters: documents attach at different levels.

    issuer        iShares
    umbrella      iShares III plc   <- prospectus (its general parts), annual report
    fund          Core MSCI World   <- the prospectus's section on this fund
    share class   IE00B4L5Y983      <- KID, past performance, factsheet

So "which funds does this text apply to?" is a property of each piece of text, not of
the document. A prospectus chunk on investment restrictions applies to every share
class of every fund in the umbrella; a KID chunk to exactly one share class. With this
table, any level can be turned into the list of share classes (ISINs) it covers.

Where the table comes from: every KID says it. The "Product" section names the fund and
the share class ('iShares Core MSCI World UCITS ETF (the "Fund"), USD Accu (the "Share
Class")'), and the "What is this product?" section names the umbrella ("Type: The Fund
is a sub-fund of iShares III plc"). `fundrag funds` rebuilds the table from the parsed
KIDs into data/universe/funds.csv, which is small, readable, and kept in git.

Two lookalikes in your corpus show why the levels matter: "iShares MSCI World UCITS ETF"
(USD Dist) and "iShares Core MSCI World UCITS ETF" (USD Accu) track the same index but
are different funds in different umbrellas (iShares plc and iShares III plc), with their
own prospectuses and costs.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from fundrag import config
from fundrag.parse.pipeline import ParsedDocument

Level = Literal["issuer", "umbrella", "fund", "share_class"]

_FUND = re.compile(r"^(?P<fund>.+?)\s*\(the [“\"]Fund[”\"]\)")
_SHARE_CLASS = re.compile(r"\(the [“\"]Fund[”\"]\),\s*(?P<cls>.+?)\s*\(the [“\"]Share Class")
_UMBRELLA = re.compile(r"sub-fund of (?P<umbrella>[^,.;()]+?plc)")


class ShareClass(BaseModel):
    isin: str
    share_class: str  # e.g. "USD Accu"
    fund: str  # e.g. "iShares Core MSCI World UCITS ETF"
    umbrella: str  # e.g. "iShares III plc"; "" if the KID does not say
    issuer: str  # e.g. "iShares"
    source_doc_id: str  # the KID this row was read from

    @property
    def name(self) -> str:
        """Fund and share class, as people write it: "... UCITS ETF, USD Accu"."""
        return f"{self.fund}, {self.share_class}" if self.share_class else self.fund


def _flat(text: str) -> str:
    return " ".join(text.split())


def from_kid(doc: ParsedDocument) -> ShareClass:
    """Read fund, share class and umbrella from one parsed KID."""
    product = _flat(doc.section("product").text) if doc.section("product") else ""
    fund = _FUND.search(product)
    share_class = _SHARE_CLASS.search(product)
    umbrella = None
    for section in doc.sections:  # usually "What is this product?", but look everywhere
        umbrella = _UMBRELLA.search(_flat(section.text))
        if umbrella:
            break
    return ShareClass(
        isin=doc.isin,
        share_class=share_class.group("cls") if share_class else "",
        fund=fund.group("fund") if fund else f"Fund with ISIN {doc.isin}",
        umbrella=umbrella.group("umbrella") if umbrella else "",
        issuer=doc.issuer,
        source_doc_id=doc.doc_id,
    )


# ---------------------------------------------------------------------------
# The table


def funds_path() -> Path:
    return config.UNIVERSE_DIR / "funds.csv"


FIELDS = ["isin", "share_class", "fund", "umbrella", "issuer", "source_doc_id"]


def save(rows: list[ShareClass], path: Path | None = None) -> Path:
    path = path or funds_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for r in sorted(rows, key=lambda r: (r.issuer, r.umbrella, r.fund, r.isin)):
            writer.writerow(r.model_dump())
    return path


class Funds:
    """The loaded table, with lookups from any level down to share classes."""

    def __init__(self, rows: list[ShareClass]):
        self.rows = rows
        self.by_isin = {r.isin: r for r in rows}

    @classmethod
    def load(cls, path: Path | None = None) -> Funds:
        path = path or funds_path()
        with path.open(encoding="utf-8", newline="") as fh:
            return cls([ShareClass(**row) for row in csv.DictReader(fh)])

    def isins(self, level: Level, name: str) -> list[str]:
        """Every share class (ISIN) under one issuer, umbrella, fund or share class."""
        if level == "share_class":
            return [name] if name in self.by_isin else []
        return [r.isin for r in self.rows if getattr(r, level) == name]

    def umbrellas(self) -> dict[str, dict[str, list[ShareClass]]]:
        """umbrella -> fund -> share classes, for printing the tree."""
        tree: dict[str, dict[str, list[ShareClass]]] = {}
        for r in self.rows:
            tree.setdefault(r.umbrella or "(umbrella unknown)", {}).setdefault(r.fund, []).append(r)
        return tree


def build_from_kids(kid_dir: Path | None = None) -> list[ShareClass]:
    """One row per share class, from the latest parsed KID of each ISIN."""
    from fundrag.collect import manifest
    from fundrag.parse import pipeline

    rows = []
    for _isin, record in sorted(manifest.latest_by_isin(manifest.load()).items()):
        try:
            doc = pipeline.load(record.doc_id, kid_dir)
        except FileNotFoundError:
            continue
        rows.append(from_kid(doc))
    return rows
