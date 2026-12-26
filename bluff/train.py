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
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .game import LIAR, MAX_DICE, N_ACTIONS, hand_rows, legal_mask, policy_layout
from .model import DIE, MINE, ODIE, PREFIX, THEIRS, Net, policy_tokens

ROOT = Path(__file__).parents[1]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
LEGAL = torch.tensor(np.stack([[legal_mask(last, n) for last in range(-1, 36)] for n in range(7)]), device=DEV)  # [total, last+1, action]
CP = PREFIX + MAX_DICE  # critic prefix: counts, dice of seat 0, dice of seat 1
CONFIGS = [(i, j) for i in (1, 2, 3) for j in (1, 2, 3)]


def deal(n_dice):
    d = torch.randint(1, 7, (len(n_dice), MAX_DICE), device=DEV)
    d = torch.where(torch.arange(MAX_DICE, device=DEV)[None] < n_dice[:, None], d, 7).sort(1).values
    return torch.where(d == 7, 0, d)


def masked_logp(logits, legal):
    return F.log_softmax(logits.masked_fill(~legal, -1e9), -1)


def bid_true(dice, bid):
    """dice: [G,2,3], bid: [G]"""
    return (dice == (bid % 6 + 1)[:, None, None]).sum((1, 2)) >= bid // 6 + 1


@torch.no_grad()
def play(nets, G, configs, steer=(None, None)):
    """Plays G rounds. nets: one network, or a pair (net for seat 0, net for seat 1)."""
    nets = nets if isinstance(nets, tuple) else (nets, nets)
    configs = torch.as_tensor(configs, device=DEV)
    cfg = configs[torch.randint(len(configs), (G,), device=DEV)]
    dice = torch.stack([deal(cfg[:, 0]), deal(cfg[:, 1])], 1)
    total = cfg.sum(1)
    bids = torch.zeros((G, 37), dtype=torch.long, device=DEV)
    acts = torch.full((G, 37), -1, device=DEV)
    last = torch.full((G,), -1, device=DEV)
    logps = []
    live = torch.arange(G, device=DEV)
    t = 0
    while len(live):
        s = t % 2
        tk = policy_tokens(dice[live, s], cfg[live, s], cfg[live, 1 - s], bids[live, :t], torch.full_like(live, s))
        lp = masked_logp(nets[s](tk, steer[s])[:, -1], LEGAL[total[live], last[live] + 1])
        a = torch.multinomial(lp.exp(), 1)[:, 0]
        full = torch.zeros((G, N_ACTIONS), device=DEV)
        full[live] = lp
        logps.append(full)
        acts[live, t] = a
        go = a != LIAR
        live, a = live[go], a[go]
        bids[live, t] = a
        last[live] = a
        t += 1
    length = (acts >= 0).sum(1)
    # The caller moved at step length-1, so the last bidder has the parity of length.
    win0 = bid_true(dice, last) == (length % 2 == 0)
    return dict(cfg=cfg, dice=dice, total=total, bids=bids[:, :t], acts=acts[:, :t], logps=torch.stack(logps, 1),
                length=length, r0=torch.where(win0, 1.0, -1.0), T=t)


def critic_tokens(g):
    T = g["T"]
    who = torch.where(torch.arange(T, device=DEV) % 2 == 0, MINE, THEIRS)
    return torch.cat([((g["cfg"][:, 0] - 1) * 3 + g["cfg"][:, 1] - 1)[:, None], DIE + g["dice"][:, 0], ODIE + g["dice"][:, 1], who + g["bids"]], 1)


def liar_value(g):
    """Exact value to the player to move of calling LIAR at each step (both hands known)."""
    prev = F.pad(g["bids"][:, :-1], (1, 0))
    cnt = (g["dice"].flatten(1)[:, None] == (prev % 6 + 1)[..., None]).sum(-1)
    return torch.where(cnt >= prev // 6 + 1, -1.0, 1.0)


@torch.no_grad()
def write_policy(net, n0, n1, path):
    """Writes the network's full strategy for a small dice configuration in the solver's format."""
    B, n = (n0 + n1) * 6, (n0, n1)
    off, last, n_act, player = policy_layout(n0, n1)
    out = np.zeros(off[-1], np.float32)
    masks = np.arange(1 << B)
    bit = (masks[:, None] >> np.arange(B)) & 1
    pop = bit.sum(1)
    order = np.argsort(-bit, 1, kind="stable")  # bids present, ascending, come first
    for t in range(B + 1):
        s = t % 2
        rows = torch.tensor(hand_rows(n[s]), device=DEV)
        H = len(rows)
        for l in np.unique(last[pop == t]):
            ms = np.nonzero((pop == t) & (last == l))[0]
            A = n_act[ms[0]]
            cols = list(range(l + 1, B)) + ([LIAR] if l >= 0 else [])
            for i in range(0, len(ms), 4096):
                mm = ms[i : i + 4096]
                N = len(mm) * H
                hist = torch.tensor(order[mm, :t], device=DEV).repeat_interleave(H, 0)
                c = lambda v: torch.full((N,), v, device=DEV)
                y = net(policy_tokens(rows.repeat(len(mm), 1), c(n[s]), c(n[1 - s]), hist, c(s)))[:, -1]
                p = F.softmax(y[:, cols].double(), -1).cpu().numpy()
                out[(off[mm][:, None] + np.arange(H * A)).ravel()] = p.ravel()
    out.tofile(path)


def evaluate_exact(net, n0, n1, tag="eval"):
    """Exact exploitability of the network for a small dice configuration (0 = perfect play)."""
    path = ROOT / f"runs/{tag}_{n0}{n1}.bin"
    write_policy(net, n0, n1, path)
    r = json.loads(subprocess.check_output([ROOT / "solver/bin/solve", "br", str(n0), str(n1), path]))
    path.unlink()
    return round(r["exploitability"], 4)


def save(net, path):
    np.savez(path, **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--games", type=int, default=8192)
    ap.add_argument("--d", type=int, default=96)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--tau0", type=float, default=0.2)
    ap.add_argument("--tau1", type=float, default=0.01)
    ap.add_argument("--kl", type=float, default=2.0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lam", type=float, default=0.8)
    ap.add_argument("--clip", type=float, default=10.0, help="cap on 1/pi when correcting the critic with sampled returns")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--configs", default="all")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval21", action="store_true", help="also evaluate the 2v1 and 1v2 games at the end")
    ap.add_argument("--minutes", type=float, default=1e9)
    ap.add_argument("--resume", help="run whose ema.npz to start from; the critic is refitted first")
    ap.add_argument("--warmup", type=int, default=150, help="critic-only iterations after --resume")
    ap.add_argument("--ema", type=float, default=0.998)
    a = ap.parse_args()
    run = ROOT / "runs" / a.name
    run.mkdir(parents=True, exist_ok=True)
    (run / "args.json").write_text(json.dumps(vars(a)))
    log = open(run / "log.jsonl", "w")
    torch.manual_seed(a.seed)
    # Bigger rounds are harder, so they get more practice.
    configs = [c for c in CONFIGS for _ in range(sum(c) - 1)] if a.configs == "all" else [tuple(map(int, x)) for x in a.configs.split(",")]
    net, critic, ema = Net(a.d, a.layers).to(DEV), Net(a.d, 3, prefix=CP).to(DEV), Net(a.d, a.layers).to(DEV)
    if a.resume:
        net.load_state_dict({k: torch.tensor(v) for k, v in np.load(ROOT / "runs" / a.resume / "ema.npz").items()})
    ema.load_state_dict(net.state_dict())
    best = 9.0
    po, qo = (torch.optim.Adam(m.parameters(), a.lr, betas=(0.9, 0.99), fused=DEV == "cuda") for m in (net, critic))
    G = a.games
    amp = torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda" and torch.cuda.get_device_capability()[0] >= 8)
    start = time.time()
    for it in range(1, a.iters + 1):
        # Progress follows the iteration count or the time budget, whichever is further along.
        frac = min(1, max(it / a.iters, (time.time() - start) / 60 / a.minutes))
        tau = a.tau0 * (a.tau1 / a.tau0) ** min(1, frac / 0.8)
        for o in (po, qo):
            o.param_groups[0]["lr"] = a.lr * (1 - 0.95 * frac)
        g = play(net, G, configs)
        T = g["T"]
        even = torch.arange(T, device=DEV) % 2 == 0
        with torch.no_grad():
            valid = g["acts"] >= 0
            act = g["acts"].clamp(min=0)
            prev = F.pad(g["bids"][:, :-1], (1, 0), value=-1)
            legal = LEGAL[g["total"][:, None], torch.where(valid, prev, -1) + 1]
            ctk = critic_tokens(g)[:, : CP + T - 1]
            Q = critic(ctk)[:, CP - 1 :].clamp(-1, 1)
            Q[..., LIAR] = liar_value(g)
            pi = g["logps"].exp() * legal
            V = (pi * Q).sum(-1)
            # Lambda returns from the mover's point of view; the sign flips every ply.
            target = torch.zeros((G, T), device=DEV)
            nxt = torch.zeros(G, device=DEV)
            for t in range(T - 1, -1, -1):
                boot = -((1 - a.lam) * (V[:, t + 1] if t + 1 < T else 0) + a.lam * nxt)
                nxt = torch.where(g["length"] == t + 1, g["r0"] * (1 if t % 2 == 0 else -1), boot) * valid[:, t]
                target[:, t] = nxt
            # Correct the critic on the action actually taken (weight capped to bound variance).
            taken = act[..., None]
            fix = (1 / pi.gather(-1, taken).clamp(min=1e-6)).clamp(max=a.clip) * (target[..., None] - Q.gather(-1, taken))
            adv = ((Q.scatter_add(-1, taken, fix) - V[..., None]) * legal)
        # One policy sequence per seat, read only at that seat's own decisions.
        tk = torch.cat([policy_tokens(g["dice"][:, s], g["cfg"][:, s], g["cfg"][:, 1 - s], g["bids"][:, : T - 1], torch.full((G,), s, device=DEV)) for s in (0, 1)])
        w = torch.cat([valid & even, valid & ~even])
        i, t = w.nonzero(as_tuple=True)
        gi = i % G
        L, old, A = legal[gi, t], g["logps"][gi, t], adv[gi, t]
        cw = (valid & (act != LIAR)).float()
        for _ in range(a.epochs):
            with amp:
                logits, qs = net(tk)[i, PREFIX - 1 + t], critic(ctk)[:, CP - 1 :]
            lp = masked_logp(logits.float(), L)
            safe = torch.where(L, lp, 0)
            ploss = -(lp.exp() * (A - tau * safe - a.kl * (safe - old))).sum(-1).mean()
            qv = qs.float().gather(-1, taken)[..., 0]
            qloss = ((qv - target).square() * cw).sum() / cw.sum()
            for m, o, l in ((net, po, ploss), (critic, qo, qloss)):
                if m is net and a.resume and it <= a.warmup:
                    continue
                o.zero_grad(set_to_none=True)
                l.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                o.step()
        with torch.no_grad():
            decay = min(a.ema, it / (it + 10))
            for e, p in zip(ema.parameters(), net.parameters()):
                e.lerp_(p, 1 - decay)
        stop = it == a.iters or (time.time() - start) / 60 > a.minutes
        if it % a.eval_every == 0 or stop:
            bid = valid & (act != LIAR)
            own = torch.where(even[None, :, None], g["dice"][:, None, 0], g["dice"][:, None, 1])
            none = ~(own == (act % 6 + 1)[..., None]).any(-1)
            rec = dict(it=it, sec=round(time.time() - start), tau=round(tau, 4), critic=round(qloss.item(), 4),
                       plies=round(g["length"].float().mean().item(), 2), bluff=round(none[bid].float().mean().item(), 3))
            rec["live11"], rec["expl11"] = evaluate_exact(net, 1, 1, a.name), evaluate_exact(ema, 1, 1, a.name)
            if stop and a.eval21:
                rec["expl21"], rec["expl12"] = evaluate_exact(ema, 2, 1, a.name), evaluate_exact(ema, 1, 2, a.name)
            save(ema, run / "ema.npz")
            if rec["expl11"] < best:
                best = rec["expl11"]
                save(ema, run / "best.npz")
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
        if stop:
            break


if __name__ == "__main__":
    main()
