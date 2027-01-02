"""The wordings and layouts of other providers than iShares.

Every case is a short excerpt in the wording of a real KID of the variety test. The rules
were first repaired with six funds, then measured once on twelve unseen ones (361 of 372
values right, see the README). What that measurement found is tested at the end.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from fundrag.extract.rules import extract_rules, find_money, parse_amount
from fundrag.parse.kid import extract_pages, split_sections
from fundrag.parse.names import read_names, read_umbrella


@pytest.mark.parametrize(
    ("text", "value"),
    [("11,960", 11960), ("11.960", 11960), ("11 960", 11960), ("1,234,567", 1234567),
     ("8.82", 8.82), ("7.00", 7), ("20", 20), ("0", 0)],
)  # fmt: skip
def test_amounts_in_every_notation(text, value):
    assert parse_amount(text) == value


@pytest.mark.parametrize(
    "line",
    ["4,500 USD 4,080 USD", "USD 4,500 USD 4,080", "$4,500 $4,080", "USD 4 500 USD 4 080",
     "4.500 USD 4.080 USD"],
)  # fmt: skip
def test_two_columns_of_money(line):
    assert find_money("What you might get back after costs " + line) == [
        (4500, "USD"), (4080, "USD"),
    ]  # fmt: skip


@pytest.mark.parametrize(
    ("isin", "product", "fund", "share_class"),
    [
        ("IE00BK5BQT80", 'Product: Vanguard FTSE All-World UCITS ETF (the "Fund") - (USD) '
         "Accumulating Shares IE00BK5BQT80 Vanguard Group (Ireland) Limited",
         "Vanguard FTSE All-World UCITS ETF", "USD Accumulating"),
        ("LU0274211480", "Xtrackers DAX UCITS ETF Share class: 1C, ISIN: LU0274211480, German",
         "Xtrackers DAX UCITS ETF", "1C"),
        ("LU0908500753", "Amundi Core STOXX Europe 600 UCITS ETF Acc A Sub-Fund of Amundi Index "
         "Solutions LU0908500753 - Currency: EUR", "Amundi Core STOXX Europe 600 UCITS ETF", "Acc"),
        ("IE00B6YX5D40", 'State Street SPDR S&P U.S. Dividend Aristocrats UCITS ETF ("Fund") a '
         "sub-fund of SSGA SPDR ETFs Europe I plc Share Class: State Street SPDR S&P U.S. "
         "Dividend Aristocrats UCITS ETF (Dist) (ISIN IE00B6YX5D40)",
         "State Street SPDR S&P U.S. Dividend Aristocrats UCITS ETF", "Dist"),
        ("LU0629459743", "Product name UBS MSCI World Socially Responsible UCITS ETF, class USD "
         "dis Manufacturer UBS", "UBS MSCI World Socially Responsible UCITS ETF", "USD dis"),
        ("IE00B3YCGJ38", 'Invesco S&P 500 UCITS ETF (the "Fund") A sub-fund of Invesco Markets '
         'plc (the "Umbrella Fund") Acc (ISIN: IE00B3YCGJ38) (the "Share Class")',
         "Invesco S&P 500 UCITS ETF", "Acc"),
    ],
)  # fmt: skip
def test_names_of_every_provider(isin, product, fund, share_class):
    names = read_names(product, isin)
    assert (names.fund, names.share_class) == (fund, share_class)


def test_umbrellas():
    assert read_umbrella(["a sub-fund of Xtrackers. The fund is"]) == "Xtrackers"
    assert read_umbrella(["A Sub-Fund of Amundi Index Solutions LU0908500753"]) == (
        "Amundi Index Solutions"
    )
    assert read_umbrella(["Product", "Type UBS (Lux) Fund Solutions is an undertaking for"]) == (
        "UBS (Lux) Fund Solutions"
    )


def _extract(**sections):
    doc = NS(isin="IE00BK5BQT80", sections=[NS(key=k, text=v) for k, v in sections.items()])
    return extract_rules(doc)


def test_scenario_names_beside_the_rows():
    """The name can stand between the two lines of its row (Vanguard, Xtrackers, UBS)."""
    f = _extract(
        performance_scenarios="Recommended holding period: 5 years\nExample Investment: USD 10 000\n"
        + "".join(
            f"What you might get back after costs USD {a} USD {b}\n{name}\n"
            f"Average return each year {p}% {q}%\n"
            for name, a, b, p, q in [
                ("Stress", "4 250", "4 060", -57.5, -20.2),
                ("Unfavourable", "7 510", "11 560", -24.9, 3.7),
                ("Moderate", "11 400", "14 950", 14.0, 10.6),
                ("Favourable", "15 100", "20 900", 51.0, 20.2),
            ]
        )
    )
    assert f.example_amount == 10000
    assert (f.stress_1y_amount, f.stress_rhp_return_pct) == (4250, -20.2)
    assert (f.favourable_rhp_amount, f.favourable_1y_return_pct) == (20900, 51.0)


def test_unusual_scenario_table_gives_no_values():
    f = _extract(performance_scenarios="What you might get back after costs USD 1 USD 2")
    assert f.stress_1y_amount is None and f.stress_rhp_amount is None


def test_costs_stand_before_or_after_their_label():
    f = _extract(
        composition_of_costs="Entry costs The Fund does not charge an entry fee. USD 0\n"
        "Management fees and other 0.14% of the value of your investment p.a. USD 14\n"
        "0.02% of the value of your investment per year. This is an estimate of the costs\n"
        "Transaction costs incurred when we buy and sell the underlying investments\n"
        "Performance fees We do not charge a performance fee.",
        costs_over_time="Total Costs \u20ac15 \u20ac120\nAnnual Cost Impact** 0.2% 0.2%",
    )
    assert (f.ongoing_costs_pct, f.transaction_costs_pct) == (0.14, 0.02)
    assert (f.entry_cost_pct, f.performance_fee_pct) == (0, 0)
    assert (f.total_costs_1y, f.total_costs_rhp, f.annual_cost_impact_rhp_pct) == (15, 120, 0.2)


def test_repeated_headings_and_footers_are_text():
    pages = ["Purpose: To inform.\nWhat are the costs?\nA\nPage 1 of 2",
             "One-off costs\nWhat are the costs?\nB"]  # fmt: skip
    sections = {s.key: s.text for s in split_sections(pages)}
    assert sections["purpose"] == "To inform."
    assert sections["costs"] == "A\nOne-off costs\nWhat are the costs?\nB"


# ------------------------------------------- what the twelve unseen KIDs brought up


@pytest.mark.parametrize(
    ("text", "index"),
    [
        ("track the performance of MSCI WORLD Index, and to minimize", "MSCI WORLD Index"),
        ('tracking the NASDAQ-100 Leveraged Notional Net Return Index (the "Benchmark"), x. The '
         "performance of the Fund may not be equal to twice the performance of the Parent Index "
         "(index)", "NASDAQ-100 Leveraged Notional Net Return Index"),
        ("track the performance of stock markets. The Fund seeks to track the performance of the "
         'MSCI ACWI IMI (All Country World Investable Market Index) Index (the "Index")',
         "MSCI ACWI IMI (All Country World Investable Market Index) Index"),
    ],
)  # fmt: skip
def test_benchmark_wordings(text, index):
    assert _extract(objectives=text).benchmark_index == index


def test_active_fund_that_holds_passive_funds():
    f = _extract(what_is="passively managed exchange traded Funds",
                 objectives="The Fund pursues an actively-managed investment strategy")  # fmt: skip
    assert f.management_style == "active"


def test_fund_held_for_less_than_a_year():
    """One column only. Its "Cost impact" is not the annual one, and not comparable."""
    row = "What you might get back after costs {} EUR\nStress\nAverage return each year {} %\n"
    f = _extract(
        performance_scenarios="Recommended holding period: 30 days\nExample Investment: 10.000 EUR\n"
        + "".join(row.format(a, r) for a, r in
                  [("9,990", -0.1), ("9,990", -0.1), ("10,000", 0.0), ("10,040", 0.4)]),
        costs_over_time="Total costs 1 EUR\nCost impact (*) 0.0 %",
    )  # fmt: skip
    assert f.rhp_years == pytest.approx(30 / 365, abs=1e-4)
    assert (f.stress_1y_amount, f.stress_rhp_amount, f.favourable_rhp_amount) == (None, 9990, 10040)
    assert (f.total_costs_1y, f.total_costs_rhp, f.annual_cost_impact_rhp_pct) == (None, 1, None)


def test_no_transaction_costs_in_words():
    f = _extract(composition_of_costs="Transaction costs We do not charge a transaction fee for")
    assert f.transaction_costs_pct == 0


def test_irish_ubs_fund():
    product = ('Product name UBS MSCI ACWI Socially Responsible UCITS ETF (the "Fund"), a sub-fund '
               'of UBS (Irl) ETF plc (the "Company"), class hEUR acc Manufacturer UBS')  # fmt: skip
    assert read_names(product, "IE00BDR55927").share_class == "hEUR acc"
    assert read_umbrella([product]) == "UBS (Irl) ETF plc"


# ------------------------------------------------------------------ page layout

LEFT = [f"left line {i} with some more words" for i in range(8)]
RIGHT = [f"right line {i} with some more words" for i in range(8)]


def _page(path, items):
    """A one-page PDF from (x, y, text) items."""
    content = "".join(f"BT /F1 12 Tf {x} {y} Td ({t}) Tj ET\n" for x, y, t in items)
    raw = (
        "%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources "
        "<< /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        "4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
        f"5 0 obj\n<< /Length {len(content)} >>\nstream\n{content}\nendstream\nendobj\n"
        "trailer\n<< /Root 1 0 R >>\n%%EOF"
    )
    path.write_bytes(raw.encode("latin-1"))
    return path


def test_two_columns_are_read_one_after_the_other(tmp_path):
    items = [(50, 760, "What is this product?")]
    items += [(50, 740 - 15 * i, t) for i, t in enumerate(LEFT)]
    items += [(300, 740 - 15 * i, t) for i, t in enumerate(RIGHT)]
    items += [(50, 600, "What are the costs?")]
    text = extract_pages(_page(tmp_path / "columns.pdf", items))[0]
    assert text.splitlines() == ["What is this product?", *LEFT, *RIGHT, "What are the costs?"]


def test_a_table_is_read_row_by_row(tmp_path):
    items = [(50, 740 - 15 * i, t) for i, t in enumerate(LEFT)]
    items += [(450, 740 - 15 * i, f"{i} USD") for i in range(8)]
    text = extract_pages(_page(tmp_path / "table.pdf", items))[0]
    assert text.splitlines()[0] == LEFT[0] + " 0 USD"
