"""Compares saved checkpoints on every setup that can be enumerated quickly: compare.py RUN/FILE ...

exploit: what a perfect opponent who knows its strategy could win per round (payoffs +1/-1, 0 = perfect play).
vs_opt:  its win rate against near-perfect play, averaged over both seats (0.5 = as good).
"""
import json
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from bluff.model import Net
from bluff.train import DEV, ROOT, evaluate_exact, write_policy

SETUPS, R = ((1, 1), (2, 1), (1, 2)), ROOT / "runs"
solve = lambda *a: json.loads(subprocess.check_output([ROOT / "solver/bin/solve", *map(str, a)]))
jobs = [subprocess.Popen([ROOT / "solver/bin/solve", "cfr", str(a), str(b), "3000" if a + b == 2 else "150", R / f"opt{a}{b}.bin"], stdout=subprocess.DEVNULL)
        for a, b in SETUPS if not (R / f"opt{a}{b}.bin").exists()]
[j.wait() for j in jobs]
for x in sys.argv[1:]:
    net = Net(96, 3).to(DEV)
    net.load_state_dict({k: torch.tensor(v) for k, v in np.load(R / x).items()})
    tag = "cmp" + x.replace("/", "_")
    ex = {f"{a}v{b}": evaluate_exact(net, a, b, tag) for a, b in SETUPS}
    f = {s: R / f"{tag}_{s[0]}{s[1]}.bin" for s in SETUPS}
    for (a, b), path in f.items():
        write_policy(net, a, b, path)
    # Dice counts are from the network's side: "2v1" means it has two dice, opening half the time.
    seat0 = {s: solve("vs", *s, f[s], R / f"opt{s[0]}{s[1]}.bin")["value"] for s in SETUPS}
    seat1 = {s: -solve("vs", *s, R / f"opt{s[0]}{s[1]}.bin", f[s])["value"] for s in SETUPS}
    base = {s: solve("vs", *s, *[R / f"opt{s[0]}{s[1]}.bin"] * 2)["value"] for s in SETUPS}
    lost = {f"{a}v{b}": round((seat0[a, b] - base[a, b] + seat1[b, a] + base[b, a]) / 4, 4) for a, b in SETUPS}
    [p.unlink() for p in f.values()]
    print(x, "exploit", ex, "win rate change vs near-perfect play", lost, flush=True)
