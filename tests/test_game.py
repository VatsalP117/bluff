import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from bluff.game import LIAR, bid_index, bid_true, hand_rows, hands, legal_mask, policy_layout

SOLVE = Path(__file__).parents[1] / "solver/bin/solve"


def solve(*args):
    return json.loads(subprocess.check_output([SOLVE, *map(str, args)]))


def test_hands():
    for n, size in [(1, 6), (2, 21), (3, 56)]:
        c, p = hands(n)
        assert len(c) == size and np.isclose(p.sum(), 1) and (c.sum(1) == n).all()


def test_rules():
    a, b = np.array([0, 0, 0, 0, 2, 0]), np.array([0, 0, 0, 0, 1, 1])
    assert bid_true(bid_index(3, 5), a, b)
    assert not bid_true(bid_index(4, 5), a, b)
    assert not legal_mask(-1, 4)[LIAR]
    m = legal_mask(bid_index(2, 6), 4)
    assert m[bid_index(3, 1)] and not m[bid_index(2, 6)] and not m[bid_index(5, 1)]


def uniform(n0, n1, path):
    off, _, n_act, player = policy_layout(n0, n1)
    np.concatenate([np.full(off[i + 1] - off[i], 1 / n_act[i], np.float32) for i in range(len(n_act))]).tofile(path)


def test_brute_force_first_reply(tmp_path):
    """A responder who is always told '2 sixes' can be checked by hand.

    The opener always bids the top bid, so the reply is forced to LIAR; the
    opener wins only if both dice are sixes: 1/36.
    """
    off, last, n_act, player = policy_layout(1, 1)
    pol = np.zeros(off[-1], np.float32)
    for i in range(len(n_act)):
        rows = pol[off[i] : off[i + 1]].reshape(-1, n_act[i])
        rows[:, 11 if i == 0 else -1] = 1
    pol.tofile(tmp_path / "p")
    r = solve("br", 1, 1, tmp_path / "p")
    assert r["br1"] == pytest.approx(1 - 2 / 36)


def test_cfr_beats_uniform(tmp_path):
    uniform(1, 1, tmp_path / "u")
    assert solve("br", 1, 1, tmp_path / "u")["exploitability"] > 0.3
    assert solve("cfr", 1, 1, 2000, tmp_path / "s")["exploitability"] < 0.002


def test_dealt_hands_use_the_shared_layout():
    """Regression: the evaluator once padded missing dice on the other side from training."""
    from bluff.train import deal

    for n in (1, 2, 3):
        dealt = {tuple(x) for x in deal(torch.full((5000,), n)).tolist()}
        assert dealt == {tuple(x) for x in hand_rows(n)}


def test_equilibrium_against_itself_has_the_game_value(tmp_path):
    solve("cfr", 1, 1, 2000, tmp_path / "s")
    assert solve("vs", 1, 1, tmp_path / "s", tmp_path / "s")["value"] == pytest.approx(-1 / 9, abs=0.002)
