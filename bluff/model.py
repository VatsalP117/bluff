"""Policy and critic transformers.

The policy sees only what a player may see: dice counts, its own dice, the bids.
It is never trained to predict the opponent's dice. The critic sees both hands,
but exists only during training and shares no weights with the policy.

Policy sequence: [counts] [die] [die] [die] [bid 0] [bid 1] ...
The decision after t bids is read at position PREFIX - 1 + t.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .game import MAX_BIDS, MAX_DICE, N_ACTIONS

PREFIX = 1 + MAX_DICE
# Vocabulary: 9 count tokens, die faces 0..6 (0 = no die), opponent's dice for the critic, bids by self/other.
COUNTS, DIE, ODIE, MINE, THEIRS = 0, 9, 16, 23, 23 + MAX_BIDS
VOCAB = 23 + 2 * MAX_BIDS


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * self.weight * (x.square().mean(-1, keepdim=True) + 1e-5).rsqrt()


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        n, t, d = x.shape
        q, k, v = (a.view(n, t, self.heads, -1).transpose(1, 2) for a in self.qkv(self.n1(x)).chunk(3, -1))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(n, t, d))
        return x + self.down(F.gelu(self.up(self.n2(x)), approximate="tanh"))


class Net(nn.Module):
    def __init__(self, d=128, layers=4, heads=4, prefix=PREFIX):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(prefix + MAX_BIDS, d)
        nn.init.normal_(self.tok.weight, std=d**-0.5)
        nn.init.normal_(self.pos.weight, std=d**-0.5)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, N_ACTIONS)

    def forward(self, tokens, steer=None, resid=None):
        """steer: (layer, vector) added to the residual stream after that many blocks.
        resid: optional list that receives the residual stream after the embedding and each block, read before any steering
        at that layer, so a probe there reports the network's own state rather than the push."""
        x = self.tok(tokens) + self.pos.weight[: tokens.shape[1]]
        for l in range(len(self.blocks) + 1):
            if l:
                x = self.blocks[l - 1](x)
            if resid is not None:
                resid.append(x)
            if steer is not None and steer[0] == l:
                x = x + steer[1]
        return self.head(self.norm(x))


def policy_tokens(own, n_own, n_opp, bids, seat):
    """own: [N,3] faces in ascending order, then 0 for missing dice; bids: [N,T] (any value where padded);
    seat: [N], 0 if this player opened."""
    mine = (torch.arange(bids.shape[1], device=bids.device)[None] % 2) == seat[:, None]
    return torch.cat([(COUNTS + (n_own - 1) * 3 + n_opp - 1)[:, None], DIE + own, torch.where(mine, MINE, THEIRS) + bids], 1)
