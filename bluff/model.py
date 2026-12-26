"""Policy and critic transformers.

The policy sees only what a player may see: dice counts, its own dice, the bids.
It is never trained to predict the opponent's dice. The critic sees both hands,
but exists only during training and shares no weights with the policy.

Policy sequence: [counts] [die] [die] [die] [bid 0] [bid 1] ...
The decision after t bids is read at position PREFIX - 1 + t.
"""
import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .game import MAX_BIDS, MAX_DICE, N_ACTIONS

PREFIX = 1 + MAX_DICE
# Vocabulary: 9 count tokens, die faces 0..6 (0 = no die), opponent's dice for the critic, bids by self/other.
COUNTS, DIE, ODIE, MINE, THEIRS = 0, 9, 16, 23, 23 + MAX_BIDS
VOCAB = 23 + 2 * MAX_BIDS


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def __call__(self, x):
        n, t, d = x.shape
        q, k, v = (a.reshape(n, t, self.heads, -1).transpose(0, 2, 1, 3) for a in mx.split(self.qkv(self.n1(x)), 3, -1))
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=(d // self.heads) ** -0.5, mask="causal")
        x = x + self.out(a.transpose(0, 2, 1, 3).reshape(n, t, d))
        return x + self.down(nn.gelu_approx(self.up(self.n2(x))))


class Net(nn.Module):
    def __init__(self, d=128, layers=4, heads=4, prefix=PREFIX):
        super().__init__()
        self.prefix = prefix
        self.tok = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(prefix + MAX_BIDS, d)
        self.blocks = [Block(d, heads) for _ in range(layers)]
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, N_ACTIONS)

    def __call__(self, tokens, return_resid=False):
        x = self.tok(tokens) + self.pos(mx.arange(tokens.shape[1]))
        resid = [x]
        for b in self.blocks:
            x = b(x)
            resid.append(x)
        y = self.head(self.norm(x))
        return (y, resid) if return_resid else y


def policy_tokens(own, n_own, n_opp, bids, seat):
    """own: [N,3] faces in ascending order, then 0 for missing dice; bids: [N,T] indices (any value where padded); seat: 0 if this player opened."""
    N, T = bids.shape
    out = np.empty((N, PREFIX + T), np.int32)
    out[:, 0] = COUNTS + (n_own - 1) * 3 + n_opp - 1
    out[:, 1:PREFIX] = DIE + own
    mine = (np.arange(T)[None] % 2) == np.asarray(seat).reshape(-1, 1)
    out[:, PREFIX:] = np.where(mine, MINE, THEIRS) + bids
    return out
