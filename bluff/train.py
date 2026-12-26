"""Self-play training: regularised policy optimisation (magnetic mirror descent style).

Each iteration plays a batch of rounds between copies of the current policy, fits a
critic Q(both hands, history, action), and moves the policy toward better actions
with a KL leash to its previous self and an entropy bonus that is annealed away.
There is no opponent data, no expert, and no reward for bluffing: only +1/-1 per round.
"""
import argparse
import json
import subprocess
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_map

from .game import LIAR, MAX_DICE, N_ACTIONS, hands, legal_mask, policy_layout
from .model import DIE, MINE, ODIE, PREFIX, THEIRS, Net, policy_tokens

ROOT = Path(__file__).parents[1]
LEGAL = np.stack([[legal_mask(last, n) for last in range(-1, 36)] for n in range(7)])  # [total, last+1, action]
CP = PREFIX + MAX_DICE  # critic prefix: counts, dice of seat 0, dice of seat 1


def deal(rng, n_dice):
    d = rng.integers(1, 7, (len(n_dice), MAX_DICE))
    d[np.arange(MAX_DICE)[None] >= n_dice[:, None]] = 7
    d.sort(1)
    d[d == 7] = 0
    return d


@mx.compile
def masked_logp(logits, legal):
    return nn.log_softmax(mx.where(legal, logits, -1e9), axis=-1)


def play(net, rng, G, configs):
    """Plays G rounds. Returns numpy arrays describing them."""
    cfg = configs[rng.integers(len(configs), size=G)]
    dice = [deal(rng, cfg[:, 0]), deal(rng, cfg[:, 1])]
    total = cfg.sum(1)
    bids = np.zeros((G, 37), np.int64)
    acts = np.full((G, 37), -1, np.int64)
    logps = np.zeros((G, 37, N_ACTIONS), np.float32)
    last = np.full(G, -1)
    live = np.arange(G)
    t = 0
    while len(live):
        s = t % 2
        # Pad the live batch to a multiple of 256 so shapes repeat and buffers are reused.
        m = -(-len(live) // 256) * 256
        idx = np.resize(live, m)
        tk = policy_tokens(dice[s][idx], cfg[idx, s], cfg[idx, 1 - s], bids[idx, :t], np.full(m, s))
        lp = np.array(masked_logp(net(mx.array(tk))[:, -1], mx.array(LEGAL[total[idx], last[idx] + 1])))[: len(live)]
        a = (lp + rng.gumbel(size=lp.shape)).argmax(1)
        acts[live, t], logps[live, t] = a, lp
        go = a != LIAR
        bids[live[go], t] = a[go]
        last[live[go]] = a[go]
        live = live[go]
        t += 1
    q, f = last // 6 + 1, last % 6 + 1
    true = (dice[0] == f[:, None]).sum(1) + (dice[1] == f[:, None]).sum(1) >= q
    length = (acts >= 0).sum(1)
    bidder = length % 2  # the caller moved at length-1, so the last bidder has the other parity
    r0 = np.where(true == (bidder == 0), 1.0, -1.0).astype(np.float32)
    return dict(cfg=cfg, dice=dice, total=total, bids=bids[:, :t], acts=acts[:, :t], logps=logps[:, :t], length=length, r0=r0, true=true, T=t)


def critic_tokens(g):
    T = g["T"]
    out = np.empty((len(g["r0"]), CP + T), np.int32)
    out[:, 0] = (g["cfg"][:, 0] - 1) * 3 + g["cfg"][:, 1] - 1
    out[:, 1:4], out[:, 4:7] = DIE + g["dice"][0], ODIE + g["dice"][1]
    out[:, CP:] = np.where(np.arange(T)[None] % 2 == 0, MINE, THEIRS) + g["bids"]
    return out


def liar_value(g):
    """Exact value to the player to move of calling LIAR at each step (both hands known)."""
    prev = np.concatenate([np.zeros((len(g["r0"]), 1), int), g["bids"][:, :-1]], 1)
    q, f = prev // 6 + 1, prev % 6 + 1
    cnt = sum((d[:, None, :] == f[:, :, None]).sum(2) for d in g["dice"])
    return np.where(cnt >= q, -1.0, 1.0).astype(np.float32)


def evaluate_exact(net, n0, n1, tag="eval"):
    """Exact exploitability of the network for a small dice configuration."""
    B = (n0 + n1) * 6
    off, last, n_act, player = policy_layout(n0, n1)
    out = np.zeros(off[-1], np.float32)
    pop = np.array([bin(m).count("1") for m in range(1 << B)])
    faces = [np.array([np.pad(np.repeat(np.arange(1, 7), c), (MAX_DICE - n, 0)) for c in hands(n)[0]]) for n in (n0, n1)]
    n = (n0, n1)
    for t in range(B + 1):
        ms = np.nonzero(pop == t)[0]
        s = t % 2
        H = len(faces[s])
        hist = np.array([[b for b in range(B) if m >> b & 1] for m in ms], np.int64).reshape(len(ms), t)
        step = max(1, 65536 // (H * (PREFIX + t)))
        for i in range(0, len(ms), step):
            mm, hh = ms[i : i + step], hist[i : i + step]
            tk = policy_tokens(np.tile(faces[s], (len(mm), 1)), n[s], n[1 - s], np.repeat(hh, H, 0), np.full(len(mm) * H, s))
            lp = masked_logp(net(mx.array(tk))[:, -1], mx.array(np.repeat(LEGAL[n0 + n1, last[mm] + 1], H, 0)))
            p = np.array(mx.exp(lp)).reshape(len(mm), H, -1)
            for j, m in enumerate(mm):
                cols = list(range(last[m] + 1, B)) + ([LIAR] if last[m] >= 0 else [])
                out[off[m] : off[m + 1]] = p[j][:, cols].ravel()
    path = ROOT / f"runs/{tag}_{n0}{n1}.bin"
    out.tofile(path)
    r = json.loads(subprocess.check_output([ROOT / "solver/bin/solve", "br", str(n0), str(n1), path]))
    path.unlink()
    return r["exploitability"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--games", type=int, default=2048)
    ap.add_argument("--d", type=int, default=96)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--tau0", type=float, default=0.1)
    ap.add_argument("--tau1", type=float, default=0.005)
    ap.add_argument("--kl", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=0.8)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--configs", default="all")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--minutes", type=float, default=1e9)
    a = ap.parse_args()
    run = ROOT / "runs" / a.name
    run.mkdir(parents=True, exist_ok=True)
    (run / "args.json").write_text(json.dumps(vars(a)))
    log = open(run / "log.jsonl", "w")
    mx.set_cache_limit(1 << 30)
    rng = np.random.default_rng(a.seed)
    mx.random.seed(a.seed)
    if a.configs == "all":
        # Bigger rounds are harder, so they get more practice.
        configs = np.array([(i, j) for i in (1, 2, 3) for j in (1, 2, 3) for _ in range(i + j - 1)])
    else:
        configs = np.array([[int(c) for c in x] for x in a.configs.split(",")])
    net, critic = Net(a.d, a.layers), Net(a.d, 2, prefix=CP)
    mx.eval(net.parameters(), critic.parameters())
    ema = tree_map(lambda x: x, net.parameters())
    sched = lambda: optim.linear_schedule(a.lr, a.lr * 0.1, a.iters * 2)
    po, qo = optim.Adam(sched()), optim.Adam(sched())

    def ploss(net, tk, sel, legal, old, q, w, tau, kl):
        lp = nn.log_softmax(mx.where(legal, net(tk)[mx.arange(tk.shape[0])[:, None], sel], -1e9), axis=-1)
        p = mx.exp(lp)
        safe = mx.where(legal, lp, 0)
        obj = (p * (q - tau * safe - kl * (safe - mx.where(legal, old, 0)))).sum(-1)
        return -(obj * w).sum() / w.sum()

    def closs(critic, tk, act, target, w):
        q = mx.take_along_axis(critic(tk)[:, CP - 1 :], act[..., None], -1)[..., 0]
        return (((q - target) ** 2) * w).sum() / w.sum()

    pstate, qstate = [net.state, po.state], [critic.state, qo.state]

    @partial(mx.compile, inputs=pstate, outputs=pstate)
    def pstep(*x):
        l, g = nn.value_and_grad(net, ploss)(net, *x)
        g, _ = optim.clip_grad_norm(g, 1.0)
        po.update(net, g)
        return l

    @partial(mx.compile, inputs=qstate, outputs=qstate)
    def qstep(*x):
        l, g = nn.value_and_grad(critic, closs)(critic, *x)
        g, _ = optim.clip_grad_norm(g, 1.0)
        qo.update(critic, g)
        return l

    start = time.time()
    for it in range(1, a.iters + 1):
        frac = it / a.iters
        tau = a.tau0 * (a.tau1 / a.tau0) ** min(1, frac / 0.8)
        g = play(net, rng, a.games, configs)
        G, T = a.games, g["T"]
        Tp = -(-(T + 1) // 4) * 4  # pad time so compiled shapes repeat
        for k, fill in (("bids", 0), ("acts", -1), ("logps", 0)):
            pad = [(0, 0), (0, Tp - T)] + [(0, 0)] * (g[k].ndim - 2)
            g[k] = np.pad(g[k], pad, constant_values=fill)
        g["T"] = Tp
        valid = (g["acts"] >= 0).astype(np.float32)
        act = np.maximum(g["acts"], 0)
        prev = np.concatenate([np.full((G, 1), -1), g["bids"][:, :-1]], 1)
        legal = LEGAL[g["total"][:, None], np.where(valid > 0, prev, -1) + 1]
        ctk = critic_tokens(g)[:, : CP + Tp - 1]
        Q = np.array(critic(mx.array(ctk))[:, CP - 1 :])
        Q[..., LIAR] = liar_value(g)
        Q = np.clip(Q, -1, 1)
        pi = np.where(legal, np.exp(g["logps"]), 0)
        V = (pi * Q).sum(-1)
        # Lambda returns from the mover's point of view; the sign flips every ply.
        target = np.zeros((G, Tp), np.float32)
        nxt = np.zeros(G, np.float32)
        sign = np.where(np.arange(Tp) % 2 == 0, 1.0, -1.0)
        for t in range(Tp - 1, -1, -1):
            end = g["length"] == t + 1
            boot = -((1 - a.lam) * (V[:, t + 1] if t + 1 < Tp else 0) + a.lam * nxt)
            target[:, t] = np.where(end, g["r0"] * sign[t], boot) * valid[:, t]
            nxt = target[:, t]
        # Correct the critic on the action actually taken (weight capped to bound variance).
        qhat = Q.copy()
        i, j = np.nonzero(valid)
        k = act[i, j]
        qhat[i, j, k] += np.minimum(1 / pi[i, j, k], 5.0) * (target[i, j] - Q[i, j, k])
        qhat = np.where(legal, qhat - V[..., None], 0).astype(np.float32)
        ql = qstep(mx.array(ctk), mx.array(act), mx.array(target), mx.array(valid * (act != LIAR)))
        # One policy sequence per seat, read only at that seat's own decisions.
        sel = [np.arange(s, Tp, 2) for s in (0, 1)]
        cat = lambda x: np.concatenate([x[:, sel[0]], x[:, sel[1]]])
        tk = np.concatenate([policy_tokens(g["dice"][s], g["cfg"][:, s], g["cfg"][:, 1 - s], g["bids"][:, : Tp - 1], np.full(G, s)) for s in (0, 1)])
        spos = np.concatenate([np.tile(PREFIX - 1 + sel[s], (G, 1)) for s in (0, 1)])
        batch = [mx.array(x) for x in (tk, spos, cat(legal), cat(g["logps"]), cat(qhat), cat(valid))]
        for _ in range(a.epochs):
            pl = pstep(*batch, mx.array(tau), mx.array(a.kl))
            mx.eval(pl, ql, pstate, qstate)
        decay = min(0.995, it / (it + 10))
        ema = tree_map(lambda e, p: decay * e + (1 - decay) * p, ema, net.parameters())
        mx.eval(ema)
        stop = (time.time() - start) / 60 > a.minutes
        if it % 20 == 0 or it == 1:
            bid = (valid > 0) & (act != LIAR)
            face = act % 6 + 1
            own = np.where((np.arange(Tp) % 2 == 0)[None], (g["dice"][0][:, None] == face[..., None]).sum(2), (g["dice"][1][:, None] == face[..., None]).sum(2))
            rec = dict(it=it, sec=round(time.time() - start), tau=round(tau, 4), critic=round(ql.item(), 4),
                       plies=round(float(g["length"].mean()), 2), bluff=round(float((own == 0)[bid].mean()), 3), r0=round(float(g["r0"].mean()), 3))
            if it % a.eval_every == 0 or it == a.iters or stop:
                live = net.parameters()
                net.update(ema)
                rec["expl11"] = round(evaluate_exact(net, 1, 1, f"{a.name}_eval"), 4)
                net.save_weights(str(run / "ema.safetensors"))
                net.update(live)
                critic.save_weights(str(run / "critic.safetensors"))
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
        if stop:
            break


if __name__ == "__main__":
    main()
