"""Read the names in a KID: fund, share class and umbrella.

Three places need them: the field table (extract/rules.py), the fund list (funds.py) and
the header of every chunk (index/chunk.py). Each used to have its own pattern, written
for the iShares wording; now there is one list, here. Every provider states the same three
things in its "Product" section, but in its own words:

    iShares       <fund> (the "Fund"), USD Accu (the "Share Class"), ISIN: ...
    Vanguard      <fund> (the "Fund") - (USD) Accumulating Shares IE00...
    Xtrackers     <fund> Share class: 1C, ISIN: ...
    Amundi        <fund> Acc A Sub-Fund of Amundi Index Solutions ...
    State Street  <fund> ("Fund") ... Share Class: <fund> (Dist) (ISIN ...)
    UBS           Product name <fund>, class USD dis Manufacturer ...
    Invesco       <fund> (the "Fund") A sub-fund of ... Acc (ISIN: ...) (the "Share Class")
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_Q = "[“”\"]"  # any kind of quotation mark
_ISIN = r"[A-Z]{2}[A-Z0-9]{9}\d"

_FUND = (
    re.compile(rf"^(?:Product(?: name)?\s*:?\s*)?(.+?)\s*\((?:the )?{_Q}Fund{_Q}\)"),
    re.compile(r"^(?:Product(?: name)?\s*:?\s*)?(.+?\bUCITS ETF)\b"),
)
_SHARE_CLASS = (
    re.compile(rf"\(the {_Q}Fund{_Q}\),\s*(.+?)\s*\(the {_Q}Share Class"),
    re.compile(r"Share class:\s*([^,()]{1,30}?),\s*ISIN", re.IGNORECASE),
    re.compile(r"Share class:.{5,150}?UCITS ETF\s*\(([^()]{1,30})\)\s*\(ISIN", re.IGNORECASE),
    re.compile(r"[,)] class (.{1,30}?) (?:Manufacturer|ISIN)\b"),
    re.compile(rf"\)\s*([A-Za-z][^()]{{0,30}}?)\s*\(ISIN:?\s*{_ISIN}\)"),
    re.compile(rf"\(the {_Q}Fund{_Q}\)\s*-\s*(.{{3,40}}?)(?: Shares)?\s+(?:ISIN:?\s*)?{_ISIN}"),
    re.compile(rf"UCITS ETF ([^,.()]{{1,30}}?) (?:A Sub-?Fund of|(?:ISIN:?\s*)?{_ISIN})", re.IGNORECASE),
)
_UMBRELLA = (
    re.compile(r"sub-fund of ((?:[^,.;()]|\((?:Irl|Lux)\))+?plc)"),
    re.compile(rf"[Ss]ub-?[Ff]und of ([A-Z][^,.;()]{{2,60}}?)(?=[,.;(]| \(| {_ISIN}|$)"),
    re.compile(r"^Type:? (.{3,60}?) is an? (?:undertaking|umbrella|open-ended)"),
)


@dataclass(frozen=True)
class Names:
    fund: str | None = None  # "iShares Core MSCI World UCITS ETF"
    share_class: str | None = None  # "USD Accu"


def _first(patterns: tuple[re.Pattern[str], ...], text: str) -> str | None:
    for pattern in patterns:
        if m := pattern.search(text):
            return m[1].strip()
    return None


def read_names(product: str, isin: str) -> Names:
    """Fund and share class from the text of the "Product" section (on one line)."""
    share_class = _first(_SHARE_CLASS, product)
    if share_class:
        share_class = re.sub(r"^\((\w+)\)", r"\1", share_class)  # "(USD) Accumulating"
    return Names(fund=_first(_FUND, product), share_class=share_class)


def read_umbrella(section_texts: list[str]) -> str | None:
    """The umbrella company, from whichever section names it first."""
    flat = [" ".join(t.split()) for t in section_texts]
    for pattern in _UMBRELLA:
        for text in flat:
            if m := pattern.search(text):
                return m[1].strip()
    return None
