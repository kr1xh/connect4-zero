# connect4-zero

An AlphaZero-style Connect Four player trained by self-play on a laptop CPU, and graded move by move against a perfect solver.

Connect Four is solved, so there is no need to guess how strong the agent is. A from-scratch C++ solver labels every legal move in a benchmark of positions with its exact score. The agent is scored on how often it picks a move that keeps the best outcome, on whether it converts won positions against perfect defence, and on how well its value head is calibrated. Random play, a one-ply heuristic and pure-rollout tree search are measured the same way.

The network is PyTorch. Self-play, the tree search, the solver and the measurement are written here.

**Status:** in progress. The plan is in [docs/design.md](docs/design.md) and the work is tracked in [issues](https://github.com/kr1xh/connect4-zero/issues).

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install -e ".[dev]"
python -m c4zero.build_solver          # compiles the solver with g++ (MinGW-w64 on Windows)
python scripts/get_pons_sets.py        # optional: the solver test sets, into data/pons/
python -m pytest -q
```

## Credits

The solver follows the method in Pascal Pons' series [Solving Connect 4: how to build a perfect AI](http://blog.gamesolver.org/), and is tested against his published test sets. The code here is a separate implementation.

## License

MIT
