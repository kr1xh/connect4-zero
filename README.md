# connect4-zero

An AlphaZero-style Connect Four player trained by self-play on a laptop CPU, and graded move by move against a perfect solver.

Connect Four is solved, so there is no need to guess how strong the agent is. A from-scratch C++ solver labels every legal move in a benchmark of positions with its exact score. The agent is scored on how often it picks a move that keeps the best outcome, on whether it converts won positions against perfect defence, and on how well its value head is calibrated. Random play, a one-ply heuristic and pure-rollout tree search are measured the same way.

The network is PyTorch. Self-play, the tree search, the solver and the measurement are written here.

<img src="docs/figures/overview.png" width="880" alt="Self-play with search feeds training, and each new net plays the next games. Saved nets are graded against the perfect solver, and the final weights are exported to the browser demo.">

Self-play and training form a loop. The orange box is the grade against the solver, and the last two boxes put the final net in the browser.

**Status:** v1.0.0. The plan in [docs/design.md](docs/design.md) is finished: the game, the solver, the benchmark, tree search, the three baselines, the network, the self-play training loop, four studies, a [page where you play the final net in your browser](https://kr1xh.github.io/connect4-zero/) and the [papers behind the work](#papers-behind-the-work). [REPORT.md](REPORT.md) has the baselines (section 0), the learning curve of the main run (1), how much search adds to the raw policy (2), Gumbel against PUCT self-play at small budgets (3) and where the value head is wrong (4). The work is tracked in [issues](https://github.com/kr1xh/connect4-zero/issues).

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

## Papers behind the work

These are the papers the code builds on.

| Paper | What this repo takes from it | Where |
|---|---|---|
| Allis, [A Knowledge-based Approach of Connect-Four: The Game is Solved: White Wins](https://oeis.org/A090224/a090224.pdf), M.Sc. thesis, Vrije Universiteit Amsterdam, 1988 | Connect Four is solved and the first player wins with perfect play (James D. Allen found it independently the same year). That is why an agent can be graded against exact scores. | [docs/design.md](docs/design.md), [src/c4zero/solver/](src/c4zero/solver/) |
| Rosin, [Multi-armed bandits with episode context](https://doi.org/10.1007/s10472-011-9258-6), Annals of Mathematics and Artificial Intelligence, 2011 | The PUCB bandit that AlphaGo's PUCT rule builds on. Rosin subtracts a penalty proportional to 1/(predictor weight) from each arm; `mcts.py` uses the AlphaZero form, a bonus weighted by the prior, so it follows the idea and not his formula. | [src/c4zero/mcts.py](src/c4zero/mcts.py) |
| Silver et al., [Mastering the game of Go without human knowledge](https://doi.org/10.1038/nature24270), Nature, 2017 | Self-play with a single net for policy and value. The search picks the move with the best value plus c_puct times the net's prior times the square root of the parent's visits over one plus the move's own. The net trains on the search's visit shares and the game result, with Dirichlet noise at the root and a temperature early in each game. | [src/c4zero/mcts.py](src/c4zero/mcts.py), [src/c4zero/selfplay.py](src/c4zero/selfplay.py), [src/c4zero/train.py](src/c4zero/train.py) |
| Silver et al., [Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm](https://arxiv.org/abs/1712.01815), arXiv, 2017 | No gating: one net is updated continually and every new net plays the next games. | [docs/design.md](docs/design.md), [src/c4zero/train.py](src/c4zero/train.py) |
| Danihelka et al., [Policy improvement by planning with Gumbel](https://iclr.cc/virtual/2022/poster/6418), ICLR, 2022 | Gumbel AlphaZero, a root search that still improves the policy at a few simulations a move. | [src/c4zero/gumbel.py](src/c4zero/gumbel.py), [REPORT.md](REPORT.md) section 3 |
| He et al., [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385), CVPR, 2016 | The residual blocks of the network. | [src/c4zero/net.py](src/c4zero/net.py) |
| Ioffe and Szegedy, [Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift](https://arxiv.org/abs/1502.03167), ICML, 2015 | Batch normalisation in the network, folded into the convolutions when the weights are exported for the browser. | [src/c4zero/net.py](src/c4zero/net.py), [scripts/export_weights.py](scripts/export_weights.py) |
| Loshchilov and Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101), ICLR, 2019 | The AdamW optimiser. | [src/c4zero/train.py](src/c4zero/train.py) |

## Credits

The solver follows the method in Pascal Pons' series [Solving Connect 4: how to build a perfect AI](http://blog.gamesolver.org/), and is tested against his published test sets. The code here is a separate implementation.

The Gumbel search was checked against DeepMind's [mctx](https://github.com/google-deepmind/mctx) (Apache-2.0) and uses its default constants.

## License

MIT
