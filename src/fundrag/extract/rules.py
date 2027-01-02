"""Extractor 1: plain text patterns ("rules"). No AI, free, instant.

Every KID is written to a template prescribed by the PRIIPs regulation, and all KIDs
of one issuer use the same wording. So most fields can be read with a regular
expression: a pattern such as "classified this product as (\\d) out of 7", where the
part in brackets is the value we want.

The weakness of rules: they only know the wording they were written for. The first
version read 33 of 33 fields from iShares KIDs and 0 to 29 from six other providers. This
version therefore leans on what the law prescribes for every KID: the four scenarios in a
fixed order, "What you might get back after costs", "% of the value of your investment
per year". Money is read in every notation seen so far (11,960 USD, USD 11 960, 11.960 EUR,
€11,960). A missed field comes back as None, never as a guess.

A note on regular expressions, as used below:
  \\d       one digit                 [\\d,]+   digits and commas, e.g. 11,960
  \\s*      any amount of space       (...)     the part we want to keep
  .+?      as little text as possible up to what follows
"""

from __future__ import annotations

import re

from fundrag.extract.schema import SCENARIOS, KidFields
from fundrag.parse.names import read_names
from fundrag.parse.pipeline import ParsedDocument

CURRENCY_NAMES = {
    "us dollar": "USD", "u.s. dollar": "USD", "euro": "EUR", "sterling": "GBP",
    "pound sterling": "GBP", "swiss franc": "CHF", "japanese yen": "JPY", "swedish krona": "SEK",
}  # fmt: skip
_SIGNS = {"€": "EUR", "$": "USD", "£": "GBP"}
_CODE = r"(?:USD|EUR|GBP|CHF|JPY|SEK|NOK|DKK|PLN|CZK|HUF|CAD|AUD|MXN|[€$£])"
_MINUS = "[-–−]"  # hyphen, en dash and the real minus sign all mean "minus"
_PCT = rf"({_MINUS}?\d+(?:\.\d+)?)\s*%"  # e.g. -25.1%

# A money amount: groups of three digits (11,960 or 11.960 or 11 960) or a plain number
# with at most two decimals (20 or 8.82), with the currency before or after it.
_NUMBER = r"(?:\d{1,3}(?:[ ,.'’\u00a0]\d{3})+(?!\d)|\d+(?:[.,]\d{1,2})?(?!\d))"
_MONEY = re.compile(
    rf"(?P<c1>{_CODE})\s?(?P<n1>{_NUMBER})|(?<![\d.,])(?P<n2>{_NUMBER})\s?(?P<c2>{_CODE})"
)
_PER_YEAR = re.compile(rf"{_PCT}\s*of the value of your investment", re.IGNORECASE)


def _num(text: str) -> float:
    """-25.1 or –17.4 -> a number (percentages: the point is always a decimal point)."""
    return float(re.sub(_MINUS, "-", text).replace(",", ""))


def parse_amount(text: str) -> float:
    """11,960 and 11.960 and 11 960 -> 11960, but 8.82 -> 8.82.

    The test is the number of digits after the sign: three means thousands. So "10.000 EUR"
    is ten thousand, as the German provider means it, also in an English text.
    """
    if re.search(r"[ ,.'’\u00a0]\d{3}$", text):
        return float(re.sub(r"\D", "", text))
    return float(text.replace(",", "."))


def find_money(text: str) -> list[tuple[float, str]]:
    """Every amount in the text, as (amount, currency code)."""
    out = []
    for m in _MONEY.finditer(text):
        code = m["c1"] or m["c2"]
        out.append((parse_amount(m["n1"] or m["n2"]), _SIGNS.get(code, code)))
    return out


def _flat(text: str) -> str:
    """Join lines and squeeze spaces, so a phrase split over two lines still matches."""
    return re.sub(r"\s+", " ", text)


def _find(pattern: str, text: str, flags: int = re.IGNORECASE) -> str | None:
    m = re.search(pattern, text, flags)
    return m.group(1).strip() if m else None


def _currency(flat: str, share_class: str, example_currency: str | None) -> str | None:
    """The share class's currency, from the clearest statement to the weakest."""
    # A hedged class says "Shares for this Share Class are denominated in Euro"; others
    # "Your shares will be denominated in US Dollar".
    name = _find(r"Share Class are denominated in ([A-Za-z ]+?)[.,]", flat) or _find(
        r"shares will be denominated in ([A-Za-z ]+?)[.,]", flat
    )
    return (
        CURRENCY_NAMES.get((name or "").lower())
        or _find(r"\bCurrency: ([A-Z]{3})\b", flat, 0)
        or _find(r"Shares of the ([A-Z]{3}) Class are issued in", flat)
        or _find(rf"\bh?({_CODE})\b", share_class, 0)  # "USD dis"; "hEUR acc" is hedged to EUR
        or example_currency  # weakest: the currency of the KID's example investment
    )


def _distribution(flat: str, share_class: str) -> str | None:
    stated = _find(r"Your shares will be (accumulating|distributing) shares", flat)
    if stated:
        return stated.lower()
    # Nearly every provider puts it into the share class's name; DWS writes 1C and 1D.
    if re.search(r"\bacc(u|umulating|umulation)?\b|^\d?C\b", share_class, re.IGNORECASE):
        return "accumulating"
    if re.search(r"\bdis(t|tributing|tribution)?\b|^\d?D\b", share_class, re.IGNORECASE):
        return "distributing"
    if re.search(r"not pay you income|non-distributing share class|income is not paid out", flat, re.IGNORECASE):
        return "accumulating"
    if re.search(r"class (declares and )?distributes|will be paid to shareholders", flat, re.IGNORECASE):
        return "distributing"
    return None


def _benchmark(flat: str) -> str | None:
    """The index the fund follows. Searched from the most to the least specific wording."""
    ishares = _find(
        r"reflects the return of the (.+?)"
        r"(?:, the Funds?[’']?s? benchmark index| \((?:the )?Index\))",
        flat,
    )
    if ishares:
        return ishares
    for pattern in (
        # "by tracking the NASDAQ-100 Leveraged Notional Net Return Index (the "Benchmark")"
        r"(?:tracking|track) (?:the )?([A-Z0-9][^()]{3,90}?)\s*\((?:the )?[“\"”]?Benchmark",
        # "track the performance of the FTSE All-World Index (the “Index”)"
        # The name must follow directly; "performance of the stock markets in ..." is skipped.
        r"(?:performance|return|exposure) (?:of|on) (?:the )?([A-Z0-9][^(]{3,90}?(?:\([^()]{3,60}\)"
        + r"[^()]{0,20}?)?)\s*\((?:the )?[“\"”]?[Ii]ndex[“\"”]?\)",
        # "track the performance of MSCI WORLD Index, and to minimize"
        r"track the performance of (?:the )?([A-Z0-9][^().]{3,90}? Index)\b",
        # "exposure on the components of the MSCI World ... Index (Net Return)"
        r"(?:performance|components) of the ([A-Z0-9][^().]{3,90}? Index)\b",
    ):
        if found := _find(pattern, flat, 0):
            return found.replace("®", "")
    return None


def _scenario_rows(text: str) -> tuple[list[list[float]], list[list[float]]]:
    """The amounts and the returns of the scenarios, one entry per scenario.

    The name of a scenario stands before, on, or after the line with its amounts, depending
    on the provider. But the law fixes the order (stress, unfavourable, moderate,
    favourable), so the n-th row belongs to the n-th scenario.
    """
    amounts, returns = [], []
    for line in text.splitlines():
        if re.search(r"What you might get back after costs", line, re.IGNORECASE):
            amounts.append([a for a, _ in find_money(line)])
        elif re.search(r"Average return each year", line, re.IGNORECASE):
            returns.append([_num(p) for p in re.findall(_PCT, line)])
    return amounts, returns


def _fee(kind: str, flat: str) -> float | None:
    """An entry, exit or performance fee: 0 if the KID says there is none."""
    if re.search(rf"(?:do|does) not charge an? {kind} fee|There is no {kind} fee", flat,
                 re.IGNORECASE):  # fmt: skip
        return 0.0
    label = "Performance fees" if kind == "performance" else f"{kind} costs"
    value = _find(rf"{label}\s+{_PCT}", flat)
    return _num(value) if value else None


def extract_rules(doc: ParsedDocument) -> KidFields:
    sections = {s.key: s.text for s in doc.sections}
    whole = "\n".join(sections.values())  # fallback: search the whole document
    flat = _flat(whole)
    out: dict = {"isin": doc.isin}
    names = read_names(_flat(sections.get("product", whole)), doc.isin)
    share_class = names.share_class or ""

    # --- Performance scenarios ----------------------------------------------------
    scenarios = sections.get("performance_scenarios", whole)
    # The KID's example: "Example Investment: USD 10,000", or just "Investment EUR 10,000".
    example = re.search(r"Investment\s*:?\s*(?=\S{0,3}\s?\d)(.{1,20})", _flat(scenarios))
    money = find_money(example[1]) if example else []
    example_currency = money[0][1] if money else None
    out["example_amount"] = money[0][0] if money else None
    holding = re.search(
        r"Recommended holding period\s*:?\s*(\d+(?:\.\d+)?)\s*(year|month|week|day)", flat,
        re.IGNORECASE,
    )  # fmt: skip
    if holding:
        per_year = {"year": 1, "month": 12, "week": 52, "day": 365}[holding[2].lower()]
        out["rhp_years"] = round(float(holding[1]) / per_year, 4)
    # A fund meant to be held for a year or less has no "after 1 year" column: its only
    # column is the recommended holding period.
    one_column = (out.get("rhp_years") or 99) <= 1

    def columns(values: list[float]) -> tuple[float | None, float | None]:
        """(after 1 year, at the recommended holding period)"""
        if len(values) >= 2:
            return values[0], values[-1]
        if len(values) == 1 and one_column:
            return (values[0] if out["rhp_years"] == 1 else None), values[0]
        return None, None

    amounts, returns = _scenario_rows(scenarios)
    for rows, what in ((amounts, "amount"), (returns, "return_pct")):
        if len(rows) != len(SCENARIOS):
            continue  # an unusual table: better no value than one in the wrong row
        for name, values in zip(SCENARIOS, rows, strict=True):
            out[f"{name}_1y_{what}"], out[f"{name}_rhp_{what}"] = columns(values)

    # --- Product -------------------------------------------------------------------
    out["share_class"] = names.share_class
    out["distribution"] = _distribution(flat, share_class)
    out["currency"] = _currency(flat, share_class, example_currency)
    out["benchmark_index"] = _benchmark(_flat(sections.get("objectives", whole))) or _benchmark(flat)
    # "passively managed" before "passive management", and the fund's own objectives before
    # the rest: an active fund of funds can mention that it holds passively managed ETFs.
    style = None
    for text in (_flat(sections.get("objectives", "")), flat):
        style = style or _find(r"\b(passive|active)ly[- ]managed", text)
        style = style or _find(r"\b(passive|active) management", text)
    out["management_style"] = style.lower() if style else None

    # --- Risk ----------------------------------------------------------------------
    sri = _find(r"classified this (?:product|fund) as (\d) out of 7", flat)
    out["sri"] = int(sri) if sri else None

    # --- Costs -----------------------------------------------------------------------
    for kind, field in (("entry", "entry_cost_pct"), ("exit", "exit_cost_pct"),
                        ("performance", "performance_fee_pct")):  # fmt: skip
        out[field] = _fee(kind, flat)
    # Both yearly costs are given as "0.14% of the value of your investment per year". By
    # law the management fees come first; the transaction costs are explained with buying
    # and selling.
    costs = _flat(sections.get("composition_of_costs", whole))
    found = list(_PER_YEAR.finditer(costs))
    for i, m in enumerate(found):
        end = found[i + 1].start() if i + 1 < len(found) else m.end() + 200
        trading = i > 0 and re.search(r"\bbuy(ing)?\b", costs[m.end() : end], re.IGNORECASE)
        out.setdefault("transaction_costs_pct" if trading else "ongoing_costs_pct", _num(m[1]))
    if value := _find(rf"Transaction costs\s+{_PCT}", flat):
        out["transaction_costs_pct"] = _num(value)
    elif re.search(r"not charge a transaction fee|no transaction (?:charges|costs|fees?)\b", costs,
                   re.IGNORECASE):  # fmt: skip
        out["transaction_costs_pct"] = 0.0

    over_time = _flat(sections.get("costs_over_time", whole))
    totals = re.search(r"Total costs (.{1,40})", over_time, re.IGNORECASE)
    if totals:
        values = [a for a, _ in find_money(totals[1])][:2]
        out["total_costs_1y"], out["total_costs_rhp"] = columns(values)
    # Only "Annual cost impact". Funds held for less than a year state a "Cost impact" that,
    # in their own words, "cannot be directly compared" with other products: left empty.
    impact = re.search(rf"Annual cost impact\s*(?:\(\*+\)|\*+)?\s*{_PCT}(?:\s*{_PCT})?", over_time,
                       re.IGNORECASE)  # fmt: skip
    if impact:
        both = [_num(v) for v in impact.groups() if v]
        out["annual_cost_impact_1y_pct"], out["annual_cost_impact_rhp_pct"] = columns(both)

    return KidFields(**{k: v for k, v in out.items() if v is not None})
