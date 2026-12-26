"""Exports a trained policy for the browser, plus reference outputs for the parity test."""
import base64
import json
import sys

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from .model import Net, policy_tokens
from .train import LEGAL, ROOT, masked_logp, play


def load(name):
    a = json.loads((ROOT / "runs" / name / "args.json").read_text())
    net = Net(a["d"], a["layers"])
    net.load_weights(str(ROOT / "runs" / name / "ema.safetensors"))
    return net, a


def main(name):
    net, a = load(name)
    params = [(k, np.array(v, np.float16)) for k, v in tree_flatten(net.parameters())]
    meta = dict(d=a["d"], layers=a["layers"], heads=4, tensors=[[k, list(v.shape)] for k, v in params])
    blob = base64.b64encode(b"".join(v.tobytes() for _, v in params)).decode()
    (ROOT / "web/model.json").write_text(json.dumps(dict(meta=meta, weights=blob)))
    g = play(net, np.random.default_rng(1), 60, np.array([[i, j] for i in (1, 2, 3) for j in (1, 2, 3)]))
    net.load_weights([(k, mx.array(v.astype(np.float32))) for k, v in params])
    cases = []
    for i in range(60):
        L = int(g["length"][i]) - 1
        s = L % 2
        n = g["cfg"][i]
        bids = g["bids"][i, :L]
        tk = policy_tokens(g["dice"][s][i : i + 1], n[s : s + 1], n[1 - s : 2 - s], bids[None], np.array([s]))
        y, resid = net(mx.array(tk), return_resid=True)
        last = int(bids[-1]) if L else -1
        p = np.array(mx.exp(masked_logp(y[:, -1], mx.array(LEGAL[n.sum()][last + 1][None]))))[0]
        cases.append(dict(dice=[int(d) for d in g["dice"][s][i] if d], nOpp=int(n[1 - s]), seat=s, bids=bids.tolist(),
                          p=p.tolist(), resid=np.array(resid[-1])[0, -1].tolist()))
    (ROOT / "web/parity.json").write_text(json.dumps(cases))
    print(f"{len(blob) / 1e6:.2f} MB, {len(cases)} parity cases")


if __name__ == "__main__":
    main(sys.argv[1])
