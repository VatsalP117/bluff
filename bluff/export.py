"""Exports a trained policy for the browser, plus reference outputs for the parity test."""
import base64
import json
import sys

import numpy as np
import torch

from .model import Net, policy_tokens
from .train import CONFIGS, DEV, LEGAL, ROOT, masked_logp, play


def load(name):
    a = json.loads((ROOT / "runs" / name / "args.json").read_text())
    net = Net(a["d"], a["layers"]).to(DEV)
    net.load_state_dict({k: torch.tensor(v) for k, v in np.load(ROOT / "runs" / name / "ema.npz").items()})
    return net.eval(), a


@torch.no_grad()
def main(name):
    net, a = load(name)
    params = [(k, v.half().cpu().numpy()) for k, v in net.state_dict().items()]
    meta = dict(d=a["d"], layers=a["layers"], heads=4, tensors=[[k, list(v.shape)] for k, v in params])
    blob = base64.b64encode(b"".join(v.tobytes() for _, v in params)).decode()
    (ROOT / "web/model.json").write_text(json.dumps(dict(meta=meta, weights=blob)))
    net.load_state_dict({k: torch.tensor(v).float() for k, v in params})
    torch.manual_seed(1)
    g = play(net, 60, CONFIGS)
    cases = []
    for i in range(60):
        L = int(g["length"][i]) - 1
        s = L % 2
        n, dice, bids = g["cfg"][i], g["dice"][i, s], g["bids"][i, :L]
        resid = []
        y = net(policy_tokens(dice[None], n[s : s + 1], n[1 - s : 2 - s], bids[None], torch.tensor([s], device=DEV)), resid=resid)
        p = masked_logp(y[:, -1], LEGAL[n.sum(), (bids[-1] if L else -1) + 1][None]).exp()[0]
        cases.append(dict(dice=[d for d in dice.tolist() if d], nOpp=int(n[1 - s]), seat=s, bids=bids.tolist(),
                          p=p.tolist(), resid=resid[-1][0, -1].tolist()))
    (ROOT / "web/parity.json").write_text(json.dumps(cases))
    print(f"{len(blob) / 1e6:.2f} MB, {len(cases)} parity cases")


if __name__ == "__main__":
    main(sys.argv[1])
