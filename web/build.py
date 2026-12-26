"""Bundles the page into one file: uv run python web/build.py RUN STEER_LAYER STEER_MAX

Needs web/model.json (from bluff.export) and runs/RUN/mind.{json,npz} (from bluff.mind).
"""
import json
import sys
from pathlib import Path

import numpy as np

W = Path(__file__).parent
run, layer, top = W.parent / "runs" / sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
z, m = np.load(run / "mind.npz"), json.loads((run / "mind.json").read_text())
r = lambda x: np.round(np.asarray(x, np.float64), 5).tolist()
mind = dict(belief=dict(layer=m["belief"]["layer"], w=r(z["belief"])), bluff=dict(layer=m["bluff"]["layer"], w=r(z["bluff"])),
            steer=dict(layer=layer, max=top, dir=r(z[f"dir{layer}"])))
data = json.dumps(dict(model=json.loads((W / "model.json").read_text()), mind=mind))
html = (W / "app.html").read_text()
findings = W / "findings.html"
for mark, text in (("/*ENGINE*/", (W / "engine.js").read_text()), ("/*DATA*/", "const DATA=" + data), ("/*APP*/", (W / "app.js").read_text()),
                   ("<!--FINDINGS-->", findings.read_text() if findings.exists() else "")):
    assert mark in html
    html = html.replace(mark, text)
(W / "dist").mkdir(exist_ok=True)
(W / "dist/index.html").write_text(html)
print(f"{len(html) / 1e6:.2f} MB")
