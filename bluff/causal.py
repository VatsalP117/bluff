"""Stricter tests of the mind-reading, for claims the first pass could not support.

1. Suspicion: a probe for "the bid I'm facing is true", against an untrained network and exact Bayes.
2. Belief, causally: push the network's activations toward "you hold face F" while it faces a bid on F.
   If it uses that belief it should call liar less. Pushing toward a different face is the control.
3. Steering: optimise one vector so that +v raises and -v lowers the bluff rate while disturbing play
   as little as possible, then measure it on fresh rounds against the plain network.

Writes runs/NAME/causal.json and causal.npz.
"""
import json
import sys

import numpy as np
import torch

from .export import load
from .game import LIAR
from .mind import duel, probe, raw
from .model import PREFIX, Net, policy_tokens
from .train import CONFIGS, DEV, LEGAL, ROOT, masked_logp, play
from sklearn.metrics import roc_auc_score


def decisions(g):
    """Every decision in a batch of rounds, as padded sequences plus the position to read."""
    k, t = (g["acts"] >= 0).nonzero(as_tuple=True)
    s = t % 2
    tk = policy_tokens(g["dice"][k, s], g["cfg"][k, s], g["cfg"][k, 1 - s], g["bids"][k], s)
    last = torch.where(t > 0, g["bids"][k, (t - 1).clamp(min=0)], -1)
    return dict(k=k, t=t, s=s, tk=tk, pos=PREFIX - 1 + t, last=last, own=g["dice"][k, s], opp=g["dice"][k, 1 - s],
                legal=LEGAL[g["total"][k], last + 1], act=g["acts"][k, t])


def logp(net, d, i, steer=None):
    return masked_logp(net(d["tk"][i], steer)[torch.arange(len(i), device=DEV), d["pos"][i]], d["legal"][i])


def bluff_mask(own):
    """[N,37]: which actions are bids on a face the player does not hold."""
    hold = torch.stack([(own == f).any(1) for f in range(1, 7)], 1)
    m = torch.zeros((len(own), 37), device=DEV)
    m[:, :36] = (~hold).float().repeat(1, 6)
    return m


def main(name, G=16000):
    net, a = load(name)
    for p in net.parameters():
        p.requires_grad_(False)
    torch.manual_seed(77)
    fresh = Net(a["d"], a["layers"]).to(DEV)
    g = play(net, G, CONFIGS)
    d = decisions(g)
    cut = int(G * 0.7)
    res, out = {}, {}

    # 1. Suspicion.
    q, f = d["last"] // 6 + 1, d["last"] % 6 + 1
    need = q - (d["own"] == f[:, None]).sum(1)
    true = ((d["opp"] == f[:, None]).sum(1) >= need).cpu().numpy()
    open_q = (d["last"] >= 0) & (need > 0) & (need <= (d["opp"] > 0).sum(1))  # neither certainly true nor impossible
    tr = ((d["k"] < cut) & open_q).nonzero()[:, 0][:20000]
    te = ((d["k"] >= cut) & open_q).nonzero()[:, 0][:6000]
    acts = {}
    for tag, m in (("trained", net), ("untrained", fresh)):
        acts[tag] = {}
        for part, i in (("tr", tr), ("te", te)):
            r = []
            with torch.no_grad():
                m(d["tk"][i], resid=r)
            acts[tag][part] = [x[torch.arange(len(i), device=DEV), d["pos"][i]].cpu().numpy() for x in r]
    ytr, yte = true[tr.cpu()], true[te.cpu()]
    res["suspicion"] = dict(rows=len(te), base=float(max(yte.mean(), 1 - yte.mean())))
    for tag in acts:
        res["suspicion"][tag] = [float(roc_auc_score(yte, probe().fit(acts[tag]["tr"][l], ytr).decision_function(acts[tag]["te"][l]))) for l in range(a["layers"] + 1)]
    sl = int(np.argmax(res["suspicion"]["trained"]))
    P = probe().fit(acts["trained"]["tr"][sl], ytr)
    res["suspicion"].update(layer=sl, accuracy=float(((P.predict_proba(acts["trained"]["te"][sl])[:, 1] > 0.5) == yte).mean()))
    with torch.no_grad():
        call = logp(net, d, te)[:, LIAR].exp().cpu().numpy()
    res["suspicion"]["corr_with_calling"] = float(np.corrcoef(-P.decision_function(acts["trained"]["te"][sl]), call)[0, 1])
    out["suspicion"] = raw(P)

    # 2. Is the belief used? One direction per face: opponents who hold it minus those who don't, given the same bid face.
    res["belief_push"] = {}
    seen = ((d["k"] < cut) & (d["t"] >= 1)).nonzero()[:, 0][:40000]
    r = []
    with torch.no_grad():
        net(d["tk"][seen], resid=r)
    has = torch.stack([(d["opp"][seen] == x).any(1) for x in range(1, 7)], 1)
    fs = d["last"][te] % 6
    for l in range(1, a["layers"] + 1):
        X = r[l][torch.arange(len(seen), device=DEV), d["pos"][seen]]
        size = X.norm(dim=1).mean()
        D = torch.stack([X[has[:, x]].mean(0) - X[~has[:, x]].mean(0) for x in range(6)])
        D = D / D.norm(dim=1, keepdim=True) * size
        with torch.no_grad():
            row = {}
            for tag, sh in (("same_face", 0), ("other_face", 3)):
                v = D[(fs + sh) % 6][:, None]
                row[tag] = [float(logp(net, d, te, (l, v * x))[:, LIAR].exp().mean()) for x in (-0.4, -0.2, 0, 0.2, 0.4)]
        res["belief_push"][l] = row

    # 3. A steering vector found by optimisation. Trained on one set of rounds, measured on others.
    bm = bluff_mask(d["own"])
    size = {}
    res["steer"] = {}
    train_i = (d["k"] < cut).nonzero()[:, 0]
    with torch.no_grad():
        r = []
        net(d["tk"][seen], resid=r)
    for l in range(1, a["layers"]):
        size = r[l][torch.arange(len(seen), device=DEV), d["pos"][seen]].norm(dim=1).mean()
        v = torch.zeros(a["d"], device=DEV, requires_grad=True)
        opt = torch.optim.Adam([v], 0.02)
        for step in range(500):
            i = train_i[torch.randint(len(train_i), (2048,), device=DEV)]
            with torch.no_grad():
                ref = logp(net, d, i)
            loss = 0
            for sign in (1, -1):
                lp = logp(net, d, i, (l, sign * v))
                p = lp.exp()
                kl = (p * (lp - ref).clamp(min=-20)).sum(1)
                bids = 1 - p[:, LIAR]
                rate = (p * bm[i]).sum() / bids.sum()
                loss = loss - sign * rate + 0.15 * kl.mean() + 1.0 * (p[:, LIAR].mean() - ref[:, LIAR].exp().mean()).abs()
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = v.detach()
        rnd = torch.randn_like(v)
        rnd = rnd / rnd.norm() * v.norm()
        A = [-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2]
        res["steer"][l] = dict(size=float(v.norm() / size), alpha=A, found=[duel(net, (l, v * x), 40000, 5) for x in A], random=[duel(net, (l, rnd * x), 40000, 5) for x in A])
        out[f"dir{l}"] = v.cpu().numpy()
    (ROOT / "runs" / name / "causal.json").write_text(json.dumps(res, indent=1))
    np.savez(ROOT / "runs" / name / "causal.npz", **out)
    rd = lambda o: json.dumps(json.loads(json.dumps(o), parse_float=lambda x: round(float(x), 3)))
    for k, x in res.items():
        print(k, rd(x) if k == "suspicion" else "\n  ".join([""] + [f"{l}: {rd(z)}" for l, z in x.items()]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
