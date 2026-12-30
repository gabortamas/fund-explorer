"""Work out which funds a question names, with plain code (no AI).

Why: every chunk's header repeats its fund's name. When the question contains that name
too, the name words decide the keyword ranking, and the words that say what is being
asked ("risk class", "costs") hardly count. The cure has two halves:

1. recognise the fund and search only inside it (a filter);
2. take the name out of the search words, so only the real question is left.

    "What is the risk class of iShares Core S&P 500 UCITS ETF, USD Accu?"
      -> fund IE00B5BMR087, remaining question "What is the risk class of ?"

People rarely type official names, so each fund gets several aliases, from the full name
down to its core ("iShares Core MSCI World UCITS ETF" -> "Core MSCI World" -> "MSCI
World"). At every place in the question the longest alias wins, so "MSCI World Small
Cap" is never mistaken for "MSCI World".

A short alias can belong to several funds: "MSCI World" fits both the Core fund (USD
Accu) and the older one (USD Dist). Then all of them are returned as candidates. Saying
"this name could mean two funds" is more honest than silently picking one. Words such as
"Acc" or "Dist" right after the name narrow the candidates down.

Limits: spelling mistakes, and descriptions such as "the American tech fund", are not
recognised. Those questions are searched across all funds, as before. That is work for
the agent (step 6).
"""

from __future__ import annotations

import re

from pydantic import BaseModel

from fundrag.funds import Funds, ShareClass

# A word: letters, digits and "&", or a currency sign standing alone ("$ Treasury Bond").
_WORD = re.compile(r"[a-z0-9&]+|[$€£]")
_SIGNS = {"$", "€", "£"}
# Words that may follow a fund's core name and still belong to it. The long forms
# "accumulating" and "distributing" are left out on purpose: they are often the question
# itself ("Is MSCI Europe accumulating or distributing?").
_ACC, _DIST = {"acc", "accu"}, {"dist"}
_TAIL = {"ucits", "etf", "etfs", "fund", "usd", "eur", "gbp"} | _ACC | _DIST


class FundMention(BaseModel):
    """One place in the question that names a fund."""

    text: str  # as written in the question
    isins: list[str]  # every share class it can mean; more than one = ambiguous
    names: list[str]  # their names, in the same order

    @property
    def ambiguous(self) -> bool:
        return len(self.isins) > 1


class FundMatch(BaseModel):
    mentions: list[FundMention]
    rest: str  # the question without the fund names


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _aliases(row: ShareClass) -> set[tuple[str, ...]]:
    """The word sequences that may stand for this fund."""
    full = _words(row.fund)
    core = full[: full.index("ucits")] if "ucits" in full else full
    core = core[1:] if core and core[0] == row.issuer.lower() else core
    variants = [core]
    if core and core[0] == "core":
        variants.append(core[1:])  # "Core MSCI World" -> "MSCI World"
    variants += [[w for w in v if w not in _SIGNS] for v in variants]  # "Core Govt Bond"
    # One-word leftovers ("bond") would match far too much.
    return {tuple(v) for v in variants if len(v) >= 2}


class FundMatcher:
    def __init__(self, funds: Funds):
        self.funds = funds
        self._by_alias: dict[tuple[str, ...], list[ShareClass]] = {}
        for row in funds.rows:
            for alias in _aliases(row):
                self._by_alias.setdefault(alias, []).append(row)
        self._longest = max((len(a) for a in self._by_alias), default=0)

    def _candidates(self, alias: tuple[str, ...], tail: list[str]) -> list[ShareClass]:
        """The funds behind an alias, narrowed down by "Acc" or "Dist" if given."""
        rows = self._by_alias[alias]
        for kind in (_ACC, _DIST):
            if kind & set(tail):
                rows = [r for r in rows if kind & set(_words(r.share_class))] or rows
        return rows

    def match(self, question: str) -> FundMatch:
        found = list(_WORD.finditer(question.lower()))
        words = [m.group() for m in found]
        mentions: list[FundMention] = []
        cuts: list[tuple[int, int]] = []  # character ranges to take out of the question
        i = 0
        while i < len(words):
            isin = words[i].upper()
            if isin in self.funds.by_isin:
                self._add(mentions, question, found[i].start(), found[i].end(),
                          [self.funds.by_isin[isin]])  # fmt: skip
                cuts.append(found[i].span())
                i += 1
                continue
            for size in range(min(self._longest, len(words) - i), 1, -1):
                alias = tuple(words[i : i + size])
                if alias not in self._by_alias:
                    continue
                end = i + size
                while end < len(words) and words[end] in _TAIL:
                    end += 1
                start = i - 1 if i and words[i - 1] == "ishares" else i
                span = (found[start].start(), found[end - 1].end())
                rows = self._candidates(alias, words[i + size : end])
                self._add(mentions, question, *span, rows)
                cuts.append(span)
                i = end
                break
            else:
                i += 1
        rest = question
        for start, end in reversed(cuts):
            rest = rest[:start] + " " + rest[end:]
        return FundMatch(mentions=mentions, rest=" ".join(rest.split()))

    @staticmethod
    def _add(mentions, question: str, start: int, end: int, rows: list[ShareClass]) -> None:
        isins = [r.isin for r in rows]
        if any(m.isins == isins for m in mentions):
            return  # the same fund named twice
        mentions.append(FundMention(text=question[start:end], isins=isins,
                                    names=[r.name for r in rows]))  # fmt: skip
