"""Rules of two-player Liar's Dice (six faces, no wilds, 1-3 dice each).

Bid index b means "at least b//6+1 dice show face b%6+1". A bid must have a higher
index than the last one. LIAR calls the last bid.
"""
from functools import lru_cache
from itertools import combinations_with_replacement
from math import factorial

import numpy as np

FACES = 6
MAX_DICE = 3
MAX_BIDS = 2 * MAX_DICE * FACES  # 36
LIAR = MAX_BIDS
N_ACTIONS = MAX_BIDS + 1


def num_bids(n0, n1):
    return (n0 + n1) * FACES


def bid_index(quantity, face):
    return (quantity - 1) * FACES + face - 1


def bid_parts(b):
    return b // FACES + 1, b % FACES + 1


@lru_cache(None)
def hands(n):
    """Face counts [H, 6] of each distinct hand, and its probability [H]."""
    counts, probs = [], []
    for combo in combinations_with_replacement(range(FACES), n):
        c = np.bincount(combo, minlength=FACES)
        ways = factorial(n)
        for x in c:
            ways //= factorial(int(x))
        counts.append(c)
        probs.append(ways / FACES**n)
    return np.array(counts, np.int32), np.array(probs, np.float64)


def hand_rows(n):
    """The hands of hands(n) as the network sees them: ascending faces, then 0 for missing dice."""
    return np.array([np.pad(np.repeat(np.arange(1, FACES + 1), c), (0, MAX_DICE - n)) for c in hands(n)[0]])


def bid_true(b, counts_a, counts_b):
    q, f = bid_parts(b)
    return int(counts_a[f - 1] + counts_b[f - 1]) >= q


def legal_mask(last, total_dice):
    """Legal actions given the last bid (-1 at the start of a round)."""
    m = np.zeros(N_ACTIONS, bool)
    m[last + 1 : total_dice * FACES] = True
    m[LIAR] = last >= 0
    return m


def policy_layout(n0, n1):
    """Matches solve.cpp: for each history bitmask, rows of [hand][action].

    Actions are the bids above the last one in order, then LIAR (not at the root).
    Returns (offsets, last_bid, n_actions, player) per history.
    """
    B = num_bids(n0, n1)
    masks = np.arange(1 << B, dtype=np.int64)
    last = np.full(1 << B, -1)
    pop = np.zeros(1 << B, np.int64)
    for b in range(B):
        on = (masks >> b) & 1
        last[on == 1] = b
        pop += on
    player = pop & 1
    n_act = B - 1 - last + (last >= 0)
    H = np.array([len(hands(n0)[1]), len(hands(n1)[1])])
    size = n_act * H[player]
    return np.concatenate([[0], np.cumsum(size)]), last, n_act, player
