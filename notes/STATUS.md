# Status (2026-12-26)

- Working and tested: rules, exact solver, browser engine (matches the Python model to under 1e-6).
- `bluff/train.py` learns on 1v1 but has not been shown to converge. Best 1v1 exploitability so far is about
  0.18 after a one-minute run (perfect play is 0). The nine-setup run was stopped at iteration 240.
- `bluff/mind.py` (belief probes, bluff probe, steering) is written but has never completed a run.

Next:
1. Port model, trainer and mind.py from MLX to PyTorch, and train on Colab. No heavy jobs on the Mac.
   Reuse the polling in `../mantis/scripts/colab_poll_and_train.py`; always stop the session afterwards.
2. Gate: low exploitability on 1v1 and 2v1, and bluffing that emerges without being rewarded.
3. Mind-reading results, then the demo page: a full match, the live belief view and the honesty slider.
