"""Reads the trained policy's mind, and tests whether the readings mean anything.

1. Belief: linear probes from the residual stream to "you hold at least one F".
   Compared with the prior, with the exact Bayesian posterior (the best anyone could do
   against this policy), and with probes on an untrained copy of the network.
2. Bluff: a linear probe, right after the network's own bid, for "I hold none of the face
   I just bid". Compared with the raw embeddings and an untrained network, and tested on
   faces and dice counts that the probe never saw.
3. Steering: add the bluff direction to the residual stream and measure what changes.

Writes runs/NAME/mind.json (results) and mind.npz (directions and probes for the page).
"""
import json
import sys
import warnings

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .export import load
from .game import LIAR, hand_rows, hands
from .model import PREFIX, Net, policy_tokens
from .train import LEGAL, ROOT, masked_logp, play

warnings.filterwarnings("ignore")
ALL = np.array([[i, j] for i in (1, 2, 3) for j in (1, 2, 3)])


def forward(net, tk, steer=None, chunk=4096):
    """Residuals [layers+1, N, T, d] and logits, optionally steered at (layer, vector)."""
    R, Y = [], []
    for i in range(0, len(tk), chunk):
        t = mx.array(tk[i : i + chunk])
        x = net.tok(t) + net.pos(mx.arange(t.shape[1]))
        rs = []
        for l in range(len(net.blocks) + 1):
            if l:
                x = net.blocks[l - 1](x)
            if steer and steer[0] == l:
                x = x + mx.array(steer[1])
            rs.append(x)
        y = net.head(net.norm(x))
        mx.eval(rs, y)
        R.append(np.stack([np.array(r) for r in rs]))
        Y.append(np.array(y))
    return np.concatenate(R, 1), np.concatenate(Y)


def collect(net, g):
    """One row per position after a bid (or at the opening), for each seat."""
    T = g["T"]
    out = []
    for s in (0, 1):
        tk = policy_tokens(g["dice"][s], g["cfg"][:, s], g["cfg"][:, 1 - s], g["bids"][:, : T - 1], np.full(len(g["r0"]), s))
        out.append(tk)
    return out


def probe():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=300))


def raw(p):
    """Collapse scaler + logistic regression into plain weights and bias."""
    s, l = p[0], p[1]
    w = l.coef_[0] / s.scale_
    return np.append(w, l.intercept_[0] - (w * s.mean_).sum())


def bayes(net, g, rows):
    """P(opponent holds each face) from the exact posterior under the network's own policy.

    rows: list of (game, seat to move, number of bids so far).
    """
    out = np.zeros((len(rows), 6))
    for n in (1, 2, 3):
        H, (cnt, prior) = hand_rows(n), hands(n)
        ids = [i for i, (k, s, t) in enumerate(rows) if g["cfg"][k, 1 - s] == n]
        for c in range(0, len(ids), 256):
            part = ids[c : c + 256]
            ks, ss, ts = (np.array(z) for z in zip(*[rows[i] for i in part]))
            T = max(1, ts.max())
            h = len(H)
            rep = np.repeat(np.arange(len(part)), h)
            tk = policy_tokens(np.tile(H, (len(part), 1)), n, g["cfg"][ks, ss][rep], g["bids"][ks, :T][rep], (1 - ss)[rep])
            _, y = forward(net, tk)
            ll = np.tile(np.log(prior), len(part))
            for t in range(T):
                b = g["bids"][ks, t][rep]
                last = g["bids"][ks, t - 1][rep] if t else np.full(len(rep), -1)
                active = (t < ts[rep]) & (t % 2 == (1 - ss)[rep])
                z = np.where(LEGAL[g["total"][ks][rep], last + 1], y[:, PREFIX - 1 + t], -1e9)
                z -= z.max(1, keepdims=True)
                lp = z[np.arange(len(b)), b] - np.log(np.exp(z).sum(1))
                ll += np.where(active, lp, 0)
            ll = ll.reshape(len(part), h)
            w = np.exp(ll - ll.max(1, keepdims=True))
            w /= w.sum(1, keepdims=True)
            out[part] = w @ (cnt > 0)
    return out


def duel(net, steer, rng, G):
    """Steered copy against the plain network, alternating seats. Returns win rate and bluff rate of the steered copy."""
    cfg = ALL[rng.integers(len(ALL), size=G)]
    from .train import deal

    dice = [deal(rng, cfg[:, 0]), deal(rng, cfg[:, 1])]
    who = np.arange(G) % 2  # seat of the steered copy
    bids = np.zeros((G, 40), np.int64)
    last, live, t = np.full(G, -1), np.arange(G), 0
    winner = np.zeros(G, int)
    nb = nbl = 0
    while len(live):
        s = t % 2
        for is_steered in (True, False):
            idx = live[(who[live] == s) == is_steered]
            if not len(idx):
                continue
            tk = policy_tokens(dice[s][idx], cfg[idx, s], cfg[idx, 1 - s], bids[idx, :t], np.full(len(idx), s))
            _, y = forward(net, tk, steer if is_steered else None)
            lp = np.array(masked_logp(mx.array(y[:, -1]), mx.array(LEGAL[cfg[idx].sum(1), last[idx] + 1])))
            a = (lp + rng.gumbel(size=lp.shape)).argmax(1)
            call, bid = idx[a == LIAR], idx[a != LIAR]
            q, f = last[call] // 6 + 1, last[call] % 6 + 1
            true = sum((dice[k][call] == f[:, None]).sum(1) for k in (0, 1)) >= q
            winner[call] = np.where(true, 1 - s, s)
            last[call] = -2
            b = a[a != LIAR]
            bids[bid, t], last[bid] = b, b
            if is_steered:
                nb += len(b)
                nbl += (~(dice[s][bid] == (b % 6 + 1)[:, None]).any(1)).sum()
        live = live[last[live] != -2]
        t += 1
    return float((winner == who).mean()), float(nbl / nb)


def main(name, G=16000):
    net, a = load(name)
    fresh = Net(a["d"], a["layers"])
    mx.eval(fresh.parameters())
    rng = np.random.default_rng(123)
    g = play(net, rng, G, ALL)
    tks = collect(net, g)
    L = a["layers"] + 1
    res = {}
    # Rows: decision points (belief) and the network's own bids (bluff).
    k, t = np.nonzero(g["acts"] >= 0)
    dec = [(i, j % 2, j) for i, j in zip(k, t)]
    kd, sd, td = (np.array(z) for z in zip(*dec))
    act = g["acts"][k, t]
    own = np.where((sd == 0)[:, None], g["dice"][0][kd], g["dice"][1][kd])
    opp = np.where((sd == 0)[:, None], g["dice"][1][kd], g["dice"][0][kd])
    n_opp = g["cfg"][kd, 1 - sd]
    isbid = act != LIAR
    bluff = ~(own == (act % 6 + 1)[:, None]).any(1)
    train = kd < G * 0.7
    test = ~train

    def grab(model):
        r = [forward(model, x)[0] for x in tks]
        at = lambda pos: np.stack([np.where((sd == 0)[:, None], r[0][l][kd, np.minimum(pos, r[0].shape[2] - 1)], r[1][l][kd, np.minimum(pos, r[1].shape[2] - 1)]) for l in range(L)])
        return at(PREFIX - 1 + td), at(PREFIX + td)

    before, after = grab(net)
    before0, after0 = grab(fresh)

    # 1. Belief, once at least one bid by the opponent has been seen.
    seen = td >= 1
    pick = np.nonzero(test & seen)[0][:3000]
    has = np.stack([(opp == f).any(1) for f in range(1, 7)], 1)
    ce = lambda p, m: float(np.mean([log_loss(has[m, f], np.clip(p[:, f], 1e-4, 1 - 1e-4), labels=[0, 1]) for f in range(6)]))
    prior = 1 - (5 / 6) ** n_opp[pick]
    post = bayes(net, g, [dec[i] for i in pick])
    res["belief"] = dict(prior=ce(np.repeat(prior[:, None], 6, 1), pick), bayes=ce(post, pick), layers=[], untrained=[])
    keep = {}
    for tag, X in (("layers", before), ("untrained", before0)):
        for l in range(L):
            p = np.zeros((len(pick), 6))
            for n in (1, 2, 3):
                m = np.nonzero(train & seen & (n_opp == n))[0][:6000]
                q = n_opp[pick] == n
                for f in range(6):
                    c = probe().fit(X[l][m], has[m, f])
                    p[q, f] = c.predict_proba(X[l][pick[q]])[:, 1]
                    if tag == "layers":
                        keep[l, n, f] = raw(c)
            res["belief"][tag].append(ce(p, pick))
            if tag == "layers":
                keep[l, "corr"] = float(np.corrcoef(p.ravel(), post.ravel())[0, 1])
    bl = int(np.argmin(res["belief"]["layers"]))
    span = res["belief"]["prior"] - res["belief"]["bayes"]
    res["belief"].update(layer=bl, share_of_possible=(res["belief"]["prior"] - res["belief"]["layers"][bl]) / span,
                         untrained_share=(res["belief"]["prior"] - min(res["belief"]["untrained"])) / span, corr_with_bayes=keep[bl, "corr"])

    # 2. Bluff signal just after its own bid.
    tr, te = np.nonzero(train & isbid)[0][:20000], np.nonzero(test & isbid)[0]
    auc = lambda X, m, n: float(roc_auc_score(bluff[n], probe().fit(X[m], bluff[m]).decision_function(X[n])))
    res["bluff"] = dict(rate=float(bluff[isbid].mean()), rows=int(len(te)), layers=[auc(after[l], tr, te) for l in range(L)],
                        untrained=[auc(after0[l], tr, te) for l in range(L)])
    pl = int(np.argmax(res["bluff"]["layers"]))
    faces = act % 6 + 1
    big = g["total"][kd] >= 5
    hold = lambda X: dict(
        new_faces=float(np.mean([auc(X, tr[faces[tr] != f], te[faces[te] == f]) for f in range(1, 7)])),
        new_sizes=auc(X, tr[~big[tr]], te[big[te]]))
    res["bluff"].update(layer=pl, transfer=hold(after[pl]), transfer_untrained=hold(after0[pl]))
    final = probe().fit(after[pl][tr], bluff[tr])
    pr = final.predict_proba(after[pl][te])[:, 1]
    res["bluff"]["accuracy"] = float(((pr > 0.5) == bluff[te]).mean())
    res["bluff"]["always_honest_accuracy"] = float(max(bluff[te].mean(), 1 - bluff[te].mean()))

    # 3. Steering: difference of means at the moment of decision, bluffs minus honest bids.
    res["steer"] = {}
    G2 = 6000
    dirs = {}
    for l in range(1, L):
        v = before[l][tr][bluff[tr]].mean(0) - before[l][tr][~bluff[tr]].mean(0)
        size = np.linalg.norm(before[l][tr], axis=1).mean()
        dirs[l] = (v / np.linalg.norm(v) * size).astype(np.float32)
    rand = np.random.default_rng(5).normal(size=a["d"])
    alphas = [-0.6, -0.3, 0, 0.3, 0.6]
    for l in dirs:
        r = (rand / np.linalg.norm(rand) * np.linalg.norm(dirs[l])).astype(np.float32)
        res["steer"][l] = dict(alpha=alphas, bluff_dir=[duel(net, (l, dirs[l] * x), np.random.default_rng(9), G2) for x in alphas],
                               random_dir=[duel(net, (l, r * x), np.random.default_rng(9), G2) for x in alphas])
    (ROOT / "runs" / name / "mind.json").write_text(json.dumps(res, indent=1))
    np.savez(ROOT / "runs" / name / "mind.npz", belief=np.array([[keep[bl, n, f] for f in range(6)] for n in (1, 2, 3)]), bluff=raw(final),
             **{f"dir{l}": d for l, d in dirs.items()})
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
