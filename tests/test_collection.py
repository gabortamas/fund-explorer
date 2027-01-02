"""The collection grows; the test sets must not notice (see `_test_funds` in cli.py)."""

from __future__ import annotations

import numpy as np
from test_agent_answer import CORPUS, FUNDS, A, B, C

from fundrag import config
from fundrag.cli import _test_funds
from fundrag.collect.universe import load_all, load_universe
from fundrag.index.semantic import SemanticIndex


def test_the_test_sets_keep_their_24_funds():
    funds = _test_funds()
    assert len(funds) == 24
    assert funds < {p.isin for p in load_all()}


def test_all_lists_are_read_together():
    everything = load_all()
    assert len(everything) == len({p.isin for p in everything}) >= 42
    assert len(load_universe(config.UNIVERSE_DIR / "variety_v1.csv")) == 18


def test_a_part_of_the_collection():
    assert set(FUNDS.only({A, C}).by_isin) == {A, C}
    index = SemanticIndex(CORPUS, np.arange(len(CORPUS) * 2).reshape(-1, 2), embedder=None)
    part = index.only({B})
    assert part.chunks and all(c.isins == [B] for c in part.chunks)
    assert (part.vectors[0] == index.vectors[CORPUS.index(part.chunks[0])]).all()
