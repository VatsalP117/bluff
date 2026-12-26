"""Fits the two readouts the page uses, and checks them on fresh rounds at every slider setting.

nose:  after its own bid, "I hold none of the face I just bid"
trust: when facing a bid, "this bid is true"
Usage: python -m bluff.readouts RUN LAYER ALPHA ALPHA ...   (needs runs/RUN/causal.npz)
"""
import json
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .export import load
from .game import LIAR
from .mind import probe, raw
from .model import PREFIX, policy_tokens
from .train import CONFIGS, DEV, ROOT, bid_true, play

NOSE, TRUST = 1, 3


@torch.no_grad()
def rows(net, G, steer, seed):
    """Activations and truth for the steered copy, which plays seat 0 or 1 against the plain network."""
    torch.manual_seed(seed)
    out = dict(nx=[], ny=[], tx=[], ty=[], hard=[])
    for s in (0, 1):
        g = play(net, G // 2, CONFIGS, steer=(steer, None) if s == 0 else (None, steer))
        r = []
        net(policy_tokens(g["dice"][:, s], g["cfg"][:, s], g["cfg"][:, 1 - s], g["bids"], torch.full((G // 2,), s, device=DEV)), steer, r)
        k, t = (g["acts"] >= 0).nonzero(as_tuple=True)
        act = g["acts"][k, t]
        m = (t % 2 == s) & (act != LIAR)
        own = g["dice"][k[m], s]
        out["nx"].append(r[NOSE][k[m], PREFIX + t[m]])
        out["ny"].append(~(own == (act[m] % 6 + 1)[:, None]).any(1))
        m = (t % 2 == s) & (t > 0)
        k, last = k[m], g["bids"][k[m], t[m] - 1]
        out["tx"].append(r[TRUST][k, PREFIX - 1 + t[m]])
        out["ty"].append(bid_true(g["dice"][k], last))
        need = last // 6 + 1 - (g["dice"][k, s] == (last % 6 + 1)[:, None]).sum(1)
        out["hard"].append((need > 0) & (need <= g["cfg"][k, 1 - s]))
    return {k: torch.cat(v).cpu().numpy() for k, v in out.items()}


def main(name, layer, alphas):
    net, _ = load(name)
    v = torch.tensor(np.load(ROOT / "runs" / name / "causal.npz")[f"dir{layer}"], device=DEV)
    tr = rows(net, 16000, None, 1)
    nose, trust = probe().fit(tr["nx"], tr["ny"]), probe().fit(tr["tx"], tr["ty"])
    res = []
    for a in alphas:
        d = rows(net, 6000, (layer, v * a), 2)
        n, t, h = nose.predict_proba(d["nx"])[:, 1], trust.predict_proba(d["tx"])[:, 1], d["hard"]
        acc = lambda p, y: round(float(((p > 0.5) == y).mean()), 3)
        res.append(dict(alpha=a, bluff_rate=round(float(d["ny"].mean()), 3), nose_acc=acc(n, d["ny"]), nose_auc=round(roc_auc_score(d["ny"], n), 3),
                        nose_when_bluffing=round(float(n[d["ny"]].mean()), 3), nose_when_honest=round(float(n[~d["ny"]].mean()), 3),
                        trust_acc=acc(t, d["ty"]), trust_acc_hard=acc(t[h], d["ty"][h]), trust_auc_hard=round(roc_auc_score(d["ty"][h], t[h]), 3)))
        print(res[-1], flush=True)
    (ROOT / "runs" / name / "readouts.json").write_text(json.dumps(res, indent=1))
    np.savez(ROOT / "runs" / name / "readouts.npz", nose=raw(nose), trust=raw(trust), steer=v.cpu().numpy())


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), [float(x) for x in sys.argv[3:]])
