# Bluff

A tiny transformer that learns Liar's Dice purely by playing itself, and a page
where you play against it while seeing what it believes.

Rules used here: two players, 1 to 3 dice each, six faces, no wild ones. A bid is
"at least Q dice, across both hands, show face F". Each bid must raise the
quantity, or keep the quantity and raise the face. Calling "liar" ends the round.

- `bluff/game.py`: rules, hands and the public-history indexing
- `solver/solve.cpp`: exact CFR+ solver and exact best response (the yardstick)
- `tests/`: `uv run python -m pytest -q`
