solver/bin/solve: solver/solve.cpp
	mkdir -p solver/bin
	clang++ -O3 -mcpu=native -std=c++17 -o $@ $<

test: solver/bin/solve
	uv run python -m pytest -q
	node --test tests/*.test.js
