# Bluff

Play it: https://bluff.vatsalp.com

A 350,000-parameter transformer that learned Liar's Dice purely by playing itself, and a page where you
play against it while reading its mind. It is drawn as a puppet: its nose grows when an internal
"I'm bluffing" signal fires (hidden until you switch it on), its glass skull shows how much it trusts your bid, and a slider pushes its
activations toward honesty or lying.

Rules: two players, 1 to 3 dice each, six faces, no wild ones.

## Results

- **Skill:** loses 0.2 to 0.35 points of win rate per round against near-perfect play in 1v1, 2v1 and 1v2.
  Bigger setups are too large to solve here. A perfect opponent that knew its whole strategy could still
  exploit it (0.06, 0.16 and 0.24 per round, payoffs +1/-1).
- **Nose:** 92% right about its own bluffs on fresh rounds (guessing "honest": 69%). AUC 0.95 against 0.85 for
  an untrained network. It does not transfer well to dice faces left out of the fit (AUC 0.61), so it is not one
  general "lying" feature.
- **Strings:** one vector moves the bluff rate from 12% to 59% (30% as trained). Random vectors of the same size
  give 35% to 37%.
- **Trust in your bid:** 78% right, and 71% on bids it cannot settle from its own dice (guessing: 63%).
- **Failed:** reading which dice it thinks you hold. An untrained network did as well, and pushing that
  signal had no face-specific effect on play.

## Layout

- `bluff/`: rules, model, trainer, and the mind-reading tests (`mind`, `causal`, `readouts`)
- `solver/solve.cpp`: exact CFR+ solver, best response and head-to-head value
- `web/`: browser engine and page. `web/build.py` bundles everything into `web/dist/index.html`
- `results/`: the final weights, training logs and test results
- `scripts/`: Colab job helper, checkpoint comparison, page checks

## Rebuild the page

    mkdir -p runs/polish && cp results/* runs/polish/
    uv run python -m bluff.export polish
    uv run python web/build.py polish
    make test && node scripts/check_page.js

To put a new build live: `cd web/dist && vercel deploy --prod` (Vercel project `bluff`).
