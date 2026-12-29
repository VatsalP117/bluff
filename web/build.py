"""Bundles the page into one file: uv run python web/build.py RUN

Needs web/model.json (from bluff.export) and runs/RUN/{causal.json,readouts.npz} (from bluff.causal, bluff.readouts).
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

W = Path(__file__).parent
run = W.parent / "runs" / sys.argv[1]
z, causal = np.load(run / "readouts.npz"), json.loads((run / "causal.json").read_text())["steer"]["1"]
r = lambda x: np.round(np.asarray(x, np.float64), 5).tolist()
# Bluff rate measured at each slider strength, shown next to the slider.
rates = [[a, x[1]] for a, x in zip(causal["alpha"], causal["found"]) if -1 <= a <= 1.5]
mind = dict(nose=dict(layer=1, w=r(z["nose"])), trust=dict(layer=3, w=r(z["trust"])), steer=dict(layer=1, dir=r(z["steer"]), rates=rates))
data = json.dumps(dict(model=json.loads((W / "model.json").read_text()), mind=mind))
html = (W / "app.html").read_text()
findings = W / "findings.html"
for mark, text in (("/*ENGINE*/", (W / "engine.js").read_text()), ("/*DATA*/", "const DATA=" + data), ("/*APP*/", (W / "app.js").read_text()),
                   ("<!--FINDINGS-->", findings.read_text() if findings.exists() else "")):
    assert mark in html
    html = html.replace(mark, text)
shutil.copytree(W / "public", W / "dist", dirs_exist_ok=True)
(W / "dist/index.html").write_text(html)
print(f"{len(html) / 1e6:.2f} MB")
