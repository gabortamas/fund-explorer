"""Tests for recognising funds in a question (index/fundmatch.py)."""

from __future__ import annotations

import pytest

from fundrag.funds import Funds, ShareClass
from fundrag.index.fundmatch import FundMatcher


def row(isin: str, fund: str, share_class: str) -> ShareClass:
    return ShareClass(isin=isin, fund=fund, share_class=share_class, umbrella="U plc",
                      issuer="iShares", source_doc_id=isin)  # fmt: skip


CORE_WORLD, WORLD = "IE00B4L5Y983", "IE00B0M62Q58"
SMALL_CAP, SP500, GOVT = "IE00BF4RFH31", "IE00B5BMR087", "IE00B4WXJJ64"
EM_ACC, EM_DIST = "IE00B4L5YC18", "IE00B0M63177"
MATCHER = FundMatcher(Funds([
    row(CORE_WORLD, "iShares Core MSCI World UCITS ETF", "USD Accu"),
    row(WORLD, "iShares MSCI World UCITS ETF", "USD Dist"),
    row(SMALL_CAP, "iShares MSCI World Small Cap UCITS ETF", "USD Accu"),
    row(SP500, "iShares Core S&P 500 UCITS ETF", "USD Accu"),
    row(GOVT, "iShares Core € Govt Bond UCITS ETF", "EUR Dist"),
    row(EM_ACC, "iShares MSCI EM UCITS ETF USD (Acc)", "USD Accu"),
    row(EM_DIST, "iShares MSCI EM UCITS ETF USD (Dist)", "USD Dist"),
]))  # fmt: skip


@pytest.mark.parametrize(("question", "isins", "rest"), [
    # the full name, as in the KID
    ("What is the risk class of iShares Core S&P 500 UCITS ETF, USD Accu?", [[SP500]],
     "What is the risk class of ?"),
    # the way people say it
    ("Is the S&P 500 ETF risky?", [[SP500]], "Is the risky?"),
    # the ISIN, in any case
    ("costs of ie00b4l5y983", [[CORE_WORLD]], "costs of"),
    # the longest name wins: this is not "MSCI World"
    ("MSCI World Small Cap costs", [[SMALL_CAP]], "costs"),
    # the currency sign may be left out
    ("Does the Core Govt Bond ETF pay out?", [[GOVT]], "Does the pay out?"),
    # two funds, in the order of the question
    ("Is S&P 500 riskier than Core MSCI World?", [[SP500], [CORE_WORLD]],
     "Is riskier than ?"),
])  # fmt: skip
def test_finds_the_fund_and_takes_its_name_out(question, isins, rest):
    match = MATCHER.match(question)
    assert [m.isins for m in match.mentions] == isins
    assert match.rest == rest


def test_a_name_that_fits_two_funds_returns_both():
    mention = MATCHER.match("What does the MSCI World ETF cost?").mentions[0]
    assert mention.isins == [CORE_WORLD, WORLD] and mention.ambiguous
    assert mention.text == "MSCI World ETF"


def test_acc_or_dist_after_the_name_decides():
    assert MATCHER.match("costs of MSCI EM Dist").mentions[0].isins == [EM_DIST]
    assert MATCHER.match("costs of MSCI EM Acc").mentions[0].isins == [EM_ACC]


def test_accumulating_stays_in_the_question():
    match = MATCHER.match("Is the MSCI EM ETF accumulating or distributing?")
    assert match.mentions[0].isins == [EM_ACC, EM_DIST]  # not decided by the question itself
    assert match.rest == "Is the accumulating or distributing?"


@pytest.mark.parametrize("question", [
    "Can I lose all my money?", "What is a UCITS ETF?", "Which core bond fund is cheap?",
])  # fmt: skip
def test_no_fund_named(question):
    match = MATCHER.match(question)
    assert match.mentions == [] and match.rest == question


def test_the_same_fund_named_twice_counts_once():
    match = MATCHER.match("Core MSCI World: what does Core MSCI World cost?")
    assert len(match.mentions) == 1 and match.rest == ": what does cost?"
