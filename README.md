# connect4-zero

An AlphaZero-style Connect Four player trained by self-play on a laptop CPU, and graded move by move against a perfect solver.

Connect Four is solved, so there is no need to guess how strong the agent is. A from-scratch C++ solver labels every legal move in a benchmark of positions with its exact score. The agent is scored on how often it picks a move that keeps the best outcome, on whether it converts won positions against perfect defence, and on how well its value head is calibrated. Random play, a one-ply heuristic and pure-rollout tree search are measured the same way.

The network is PyTorch. Self-play, the tree search, the solver and the measurement are written here.

**Status:** v0.4.0: the game, the solver, the benchmark, tree search, the three baselines, the network, the self-play training loop, four studies and a [page where you play the final net in your browser](https://kr1xh.github.io/connect4-zero/). [REPORT.md](REPORT.md) has the baselines (section 0), the learning curve of the main run (1), how much search adds to the raw policy (2), Gumbel against PUCT self-play at small budgets (3) and where the value head is wrong (4). The plan is in [docs/design.md](docs/design.md) and the work is tracked in [issues](https://github.com/kr1xh/connect4-zero/issues).

## Play it

[Play against the network in your browser](https://kr1xh.github.io/connect4-zero/). After each of its moves the page shows what the net thought: its first guess for every column, where its search put its simulations, and how it rates the position. It is the final net of the main run, generation 463. It runs on your machine and makes mistakes, which [REPORT.md](REPORT.md) measures against the perfect solver.

<img src="docs/figures/web-demo.png" width="420" alt="The page in the middle of a game: the board, and under it the net's first guess and search share for each column">

The page is plain JavaScript in [web/](web/), with no build step. CI checks it against the Python code: the network's outputs match PyTorch within 1e-4 (the worst error on the shipped weights is 8.6e-6), and with a stand-in network the search returns the same visit counts as the Python search.

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cpu   # CPU-only torch
python -m c4zero.build_solver          # compiles the solver with g++ (MinGW-w64 on Windows)
python scripts/get_pons_sets.py        # optional: the solver test sets, into data/pons/
python -m pytest -q                    # the browser-code tests run under Node 22 and are skipped without it
```

## Training

```bash
python -m c4zero.train --name main --generations 100
```

`--generations` is the total to reach. The same command resumes a stopped run from `models/main/checkpoint.pt`; each generation's results are a line in `results/main.jsonl`.

## Studies

Each study writes its figure and tables into [REPORT.md](REPORT.md). Most take hours on a 4-core laptop CPU; add `--replot` to a study's command to redraw its figure and tables from the saved results.

```bash
python -m experiments.baselines                           # section 0, under an hour
python -m experiments.study1 --name main --minutes 320    # section 1, trains the main run and grades it
python -m experiments.study2 --name main                  # section 2, grades three checkpoints at several search budgets
python -m experiments.study3 --minutes 40 --workers 4     # section 3, eight nets of 40 minutes each
python -m experiments.study4 --name main                  # section 4, seconds, needs the main run's weights
```

## Benchmark

`bench/positions.tsv` holds 3,500 positions, one per mirror pair, with the solver's score for every legal move: 1,000 each at plies 10–19, 20–29 and 30+, and 500 at plies 4–9, where solving is slowest. Each row is `moves`, `ply`, the seven scores (`x` for a full column) and the flags `win` (the side to move can win at once) and `block` (the opponent threatens to). The file resumes, so it can be extended:

```bash
python -m c4zero.bench label --band 4-9 --n 1000 --workers 3
```

## Credits

The solver follows the method in Pascal Pons' series [Solving Connect 4: how to build a perfect AI](http://blog.gamesolver.org/), and is tested against his published test sets. The code here is a separate implementation.

## License

MIT
