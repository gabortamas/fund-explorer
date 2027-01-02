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

With several providers, "S&P 500" fits an iShares and an Invesco fund. A provider named in
the question ("the Invesco S&P 500 ETF") narrows the candidates down too. And if the
provider stands right before the name but has no such fund in the collection ("Vanguard S&P
500"), nothing is recognised: another provider's fund would be the wrong answer.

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
# The same in the names of share classes, where it is never a question ("1C" is DWS's way).
_KIND = {"acc": _ACC | {"accumulating", "1c"}, "dist": _DIST | {"dis", "distributing", "1d"}}
_ALSO_CALLED = {"state street": ["spdr"], "xtrackers": ["dws"], "ishares": ["blackrock"]}
# Words at the start of a name that people leave out ("Vanguard All-World"), and "Swap" at
# its end: an ETF on the MSCI World is a candidate for "MSCI World" whatever its technique.
_PREFIXES = ("spdr", "ii", "core", "eqqq", "ftse", "s&p", "bloomberg", "eur")
_SUFFIX = "swap"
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
    issuer = _words(row.issuer)
    core = core[len(issuer) :] if core[: len(issuer)] == issuer else core
    variants = [core]
    for prefix in _PREFIXES:
        if variants[-1][:1] == [prefix]:
            variants.append(variants[-1][1:])  # "Core MSCI World" -> "MSCI World"
    variants += [v[:-1] for v in variants if v[-1:] == [_SUFFIX]]
    variants += [[w for w in v if w not in _SIGNS] for v in variants]  # "Core Govt Bond"
    variants += [_join_us(v) for v in variants]
    # One-word leftovers ("bond") would match far too much.
    aliases = {tuple(v) for v in variants if len(v) >= 2}
    if len(core) == 1:  # "DAX" alone is an index, but "Xtrackers DAX" is a fund
        aliases |= {(*name, *core) for name in issuer_names(row.issuer)}
    return aliases


def _join_us(words: list[str]) -> list[str]:
    """"S&P U.S. Dividend" is split into "u", "s"; people type "US"."""
    return re.sub(r"(?<!\S)u s(?!\S)", "us", " ".join(words)).split()


def issuer_names(issuer: str) -> list[tuple[str, ...]]:
    """How people call a provider, as word sequences."""
    names = [issuer, *_ALSO_CALLED.get(issuer.lower(), [])]
    return [tuple(_words(n)) for n in names]


def issuers_in(text: str, funds: Funds) -> set[str]:
    """The providers of the collection that a text names."""
    padded = f" {' '.join(_words(text))} "
    return {i for i in {r.issuer for r in funds.rows}
            if any(f" {' '.join(name)} " in padded for name in issuer_names(i))}  # fmt: skip


class FundMatcher:
    def __init__(self, funds: Funds):
        self.funds = funds
        self._by_alias: dict[tuple[str, ...], list[ShareClass]] = {}
        for row in funds.rows:
            for alias in _aliases(row):
                self._by_alias.setdefault(alias, []).append(row)
        self._longest = max((len(a) for a in self._by_alias), default=0)

    def _candidates(
        self, alias: tuple[str, ...], tail: list[str], named: set[str], before: str | None
    ) -> list[ShareClass]:
        """The funds behind an alias, narrowed down by "Acc" or "Dist" if given, and by the
        providers the question names. `before`: the provider right before the name."""
        rows = self._by_alias[alias]
        of_named = [r for r in rows if r.issuer in named]
        if before and not any(r.issuer == before for r in rows):
            return []
        rows = of_named or rows
        for asked, kind in ((_ACC, _KIND["acc"]), (_DIST, _KIND["dist"])):
            if asked & set(tail):
                rows = [r for r in rows if kind & set(_words(r.share_class))] or rows
        return rows

    def _issuer_before(self, words: list[str], i: int) -> tuple[str | None, int]:
        """(the provider named right before position i, where its name starts)"""
        for issuer in {r.issuer for r in self.funds.rows}:
            for name in issuer_names(issuer):
                if i >= len(name) and tuple(words[i - len(name) : i]) == name:
                    _, start = self._issuer_before(words, i - len(name))  # "State Street SPDR"
                    return issuer, start
        return None, i

    def match(self, question: str) -> FundMatch:
        found = list(_WORD.finditer(question.lower()))
        words = [m.group() for m in found]
        mentions: list[FundMention] = []
        cuts: list[tuple[int, int]] = []  # character ranges to take out of the question
        named = issuers_in(question, self.funds)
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
                before, start = self._issuer_before(words, i)
                span = (found[start].start(), found[end - 1].end())
                rows = self._candidates(alias, words[i + size : end], named, before)
                if not rows:  # that provider has no such fund here
                    i = end
                    break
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
