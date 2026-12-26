ARCH := $(if $(filter Darwin,$(shell uname)),-mcpu=native,-march=native)

solver/bin/solve: solver/solve.cpp
	mkdir -p solver/bin
	$(CXX) -O3 $(ARCH) -std=c++17 -o $@ $<

test: solver/bin/solve
	uv run python -m pytest -q
	node --test tests/*.test.js
