"""Exact exploitability of saved checkpoints on every setup that can be enumerated quickly: compare.py RUN/FILE ..."""
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from bluff.model import Net
from bluff.train import DEV, ROOT, evaluate_exact

for x in sys.argv[1:]:
    net = Net(96, 3).to(DEV)
    net.load_state_dict({k: torch.tensor(v) for k, v in np.load(ROOT / "runs" / x).items()})
    print(x, {f"{a}v{b}": evaluate_exact(net, a, b, "cmp" + x.replace("/", "_")) for a, b in ((1, 1), (2, 1), (1, 2))}, flush=True)
