# Design

## Goal

Train an AlphaZero-style Connect Four player by self-play on a 4-core laptop CPU with no GPU. Measure it against perfect play rather than against other bots. Connect Four is solved (Allis 1988), so an exact solver can grade every move the agent makes.

What comes out:

- a self-play agent with tree search
- a small set of measured studies in `REPORT.md`
- a browser page where people can play against it

The network is PyTorch. Self-play, the tree search, the solver and all the measurement are written here.

## Layout

| Module | What |
|---|---|
| `c4zero.game` | Bitboard position, using Pascal Pons' layout: two integers with 7 bits per column. Play, legal moves, win check by shifts, draw, key, mirror (for augmentation), move strings like `"4453"`, and the 2×6×7 input planes. |
| `c4zero.solver` | Exact negamax solver in C++: alpha-beta, center-first move order, transposition table, null-window iterative search. Built as a shared library with g++ and loaded with ctypes. `solve(pos)` returns the score; `move_scores(pos)` returns the score of each legal move. |
| `c4zero.mcts` | PUCT search (Rosin 2011; Silver et al. 2017) with network priors, Dirichlet noise at the root, a temperature schedule and sign-flipping backup. Leaf evaluation is batched across many games at once. A random-rollout evaluator serves as the pure-MCTS baseline. |
| `c4zero.net` | Small ResNet. Input: 2 planes 6×7 (side to move, opponent). Output: policy over 7 moves and a tanh value. Width and depth are set by timing; the target is a batch of 256 in about 10 ms. |
| `c4zero.selfplay`, `c4zero.train` | Generation loop: self-play, mirror augmentation, a replay buffer of recent generations, training, a checkpoint, then a benchmark evaluation. Resumable. Metrics go to `results/` and checkpoints to `models/`, both ignored by git. |
| `c4zero.bench` | The benchmark and its metrics. |
| `experiments/` | One module per study, `python -m experiments.<name>`, with `--replot`. Each regenerates its table in `REPORT.md` and its figure in `docs/figures/`. |
| `web/` | Play-in-browser demo: plain JavaScript game, search and network forward pass with exported weights. No build step. Served by GitHub Pages. |

## Conventions

- Columns are 0–6 in code. Move strings use 1–7, as in Pons' test files.
- Scores follow Pons' convention, from the side to move's point of view.
  - A positive score means a win: 22 minus the number of stones the side to move has once it plays its winning stone. A quicker win scores higher.
  - 0 means a draw.
  - A negative score means a loss, scored the same way from the opponent's side.
  - Positions that aren't finished score between −18 and +18.

## How the agent is graded

**Benchmark.**
- Positions are sampled from varied play (random, and a heuristic with some randomness) in four ply bands: 4–9, 10–19, 20–29 and 30+.
- Each position is labelled with the exact score of every legal move.
- Positions that are mirror images of each other are kept once.
- The labels are small text, committed as `bench/positions.tsv`.
- The target is about 1,000 positions per band. A band shrinks to what the solver can label in about 3 hours, and the 4–9 band is dropped if even a small sample doesn't fit. Solving time is measured first.
- Only positions where at least two legal moves score differently are kept; a position where every move scores the same tests nothing.
- **Measured outcome.** Labelling 20 positions per band on 3 workers took 2.3 s (30+), 1.4 s (20–29), 4.4 s (10–19) and 379 s (4–9). Projected to 1,000 rows, that is under 4 minutes for each of the three later bands and about 5.3 hours for 4–9. So 30+, 20–29 and 10–19 get 1,000 positions each, and 4–9 gets 500 (about 2.6 hours). The 4–9 numbers are reported with that smaller sample.

**Metrics.**
1. **Move accuracy, per band.** Value accuracy counts the chosen move as right if it keeps the best outcome class (win, draw or loss). Exact accuracy counts it right only if its score is the maximum. Both are reported for the raw policy and for search.
2. **Conversion.** From benchmark positions the side to move theoretically wins, the agent plays to the end against the perfect solver. Conversion is the share it actually wins. The same is measured for draws held from drawn positions. This avoids having to solve the opening.
3. **Value calibration.** The predicted value against the true outcome.

**Baselines.** These are measured on the same benchmark:
- random play
- a one-ply heuristic that takes a win, blocks an immediate loss and otherwise plays the most central move
- pure-rollout MCTS at 1,000 simulations

## Network size

`scripts/time_net.py` times a batch of 256 on the 4-core laptop (Ryzen 7 3700U, 4 threads). Evaluation is the forward pass under `no_grad`, as search calls it; the mirror column averages the net over the board and its mirror image; training is forward, backward and one Adam step.

| Filters × blocks | Parameters | Eval ms | Eval ms, mirror-averaged | Train step ms |
|---|---|---|---|---|
| 16 × 2 | 13,130 | 8.0 | 12.3 | 46 |
| 16 × 4 | 22,474 | 11.1 | 22.3 | 85 |
| **24 × 2** | **24,898** | **11.2** | **20.7** | **79** |
| 24 × 3 | 35,362 | 15.6 | 30.3 | 107 |
| 32 × 1 | 22,714 | 9.2 | 20.0 | 69 |
| 32 × 2 | 41,274 | 16.3 | 31.1 | 115 |
| 32 × 3 | 59,834 | 22.5 | 46.8 | 157 |
| 48 × 2 | 87,850 | 32.7 | 71.0 | 232 |
| 64 × 3 | 226,842 | 82.5 | 160.7 | 604 |

The default is 24 × 2: it meets the target of about 10 ms, and its five 3×3 convolutions let every cell see the whole 7-column board. At the same cost, 16 × 4 has more depth but less width. Mirror averaging gives exactly mirror-equivariant outputs, a plain convolution cannot, and kernels tied to be mirror-symmetric would stop it telling the two diagonals apart. It doubles the cost, so it is off by default and self-play uses mirrored copies of its positions instead. A larger net is a question for the main run.

## Self-play: one process or workers

`scripts/profile_selfplay.py` on the same laptop, 50 simulations a move. In one process the time splits almost evenly between the network (51%) and the tree search in Python (48%).

| Setup | Games/s | Examples/s | Summed peak memory |
|---|---|---|---|
| 1 process, 4 torch threads, 32 games at once | 3.09 | 58 | 236 MB |
| 1 process, 4 torch threads, 64 games at once | 3.75 | 85 | 237 MB |
| 1 process, 4 torch threads, 256 games at once | 5.19 | 114 | 295 MB |
| **3 workers, 1 torch thread each, 85 games each** | **10.67** | **219** | **1,015 MB** |

The rule, set before measuring: use workers only if they give at least 1.5 times the games per second of one process and stay under 1.2 GB. They give 2.1 times, so self-play uses 3 workers (`SelfPlayPool`), started once per run. A generation starts at 192 games (64 a worker) of 50 simulations, then 100 training steps; the pilot run in the next phase retunes these.

## The training loop

Starting values, to be retuned by the pilot run:

| Setting | Value |
|---|---|
| Workers, games per generation, simulations per move | 3, 192, 50 |
| Root noise | Dirichlet 1.0, fraction 0.25 |
| Temperature | 1 for the first 10 plies, then the most-visited move |
| c_puct | 1.5 |
| Replay window | last 5 generations, mirrored with probability 1/2 when sampled |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4, batch 256, 100 steps per generation |
| Targets | root visit shares; game result for the side to move |
| Gating | none: every new net plays the next games |
| Grading each generation | raw policy and 50-simulation search on 100 benchmark positions per ply band |

A generation writes its metrics line, its weights and then the checkpoint. The checkpoint is written last and swapped in whole, so a killed run redoes the unfinished generation.

Smoke run, 3 generations as a hidden scheduled task (`scripts/train.vbs`), with the main process killed during generation 1 and the same command run again:

| Generation | Games so far | Mean game length | Self-play s so far | Training s so far |
|---|---|---|---|---|
| 0 | 192 | 21.5 | 28 | 6 |
| 1 | 384 | 18.6 | 55 | 10 |
| 2 | 576 | 18.7 | 76 | 15 |

The metrics held each generation once, all three weight files existed, and the whole process tree used about 1.1 GB. A generation took 29 to 38 seconds including grading. The first kill found that the three workers outlived the main process; they now exit with it. Three generations say nothing about learning: that is Study 1.

## Pilot: choosing the main run's settings

`python -m experiments.pilot`: the default and four changes of one setting each, 12 minutes of self-play and training apiece, then the last net graded on the whole benchmark with 50 simulations. The rule, written down before the runs: change a setting only if it beats the default by at least 4 points in value accuracy with search, averaged over plies 4–9 and 10–19 (the later bands are high before any training).

| Config | Generations | Games | Counted seconds per generation | Plies 4–9 and 10–19, search | Same, raw policy | Value error |
|---|---|---|---|---|---|---|
| default | 18 | 3,456 | 40 | 85.8 | 77.5 | 0.653 |
| 32 filters | 11 | 2,112 | 69 | 84.7 | 74.1 | 0.687 |
| 100 simulations | 8 | 1,536 | 91 | 80.8 | 71.4 | 0.745 |
| learning rate 3e-3 | 15 | 2,880 | 49 | 87.1 | 74.8 | 0.817 |
| 96 games per generation | 31 | 2,976 | 24 | 84.9 | 76.2 | 0.764 |

The main run keeps the default. The higher learning rate leads by 1.3 points, under the threshold, and its value error is much worse. The default's value error of 0.653 is below 0.837, which is what always answering "draw" scores, so the loop learns.

Limits: one seed per config; 12 minutes favours settings that learn fast, such as a small net or a high learning rate; and the laptop's speed was uneven, which matters when configs get equal time. The 32-filter run played 58 positions a second in its first half and 108 in its second, and the higher-learning-rate run 86 and then 129, so both may have had fewer generations than they should. The default held 128 and 125.

## Milestones

**v0.1 Foundations**
- The game, with a Hypothesis test against a naive board.
- The solver, checked against Pons' published test sets and a slow Python negamax.
- The labelled benchmark.
- Batched MCTS, with stub-evaluator tests.
- The three baselines.

**v0.2 Self-play**
- The network, with tests for shapes, mirror equivariance and overfitting a tiny batch.
- The self-play loop. It gets profiled before anything is optimized, to choose between one batched process and worker processes.
- The main run, which is Study 1: move accuracy, conversion and calibration against games played and wall-clock time, with the baselines as reference lines.

**v0.3 Studies**
- **Study 2, search vs network.** The raw policy against search at 0, 25, 100, 400 and 1,600 simulations, on early, middle and final checkpoints.
- **Study 3, Gumbel AlphaZero at small budgets** (Danihelka et al. 2022), against PUCT at 2, 4, 8 and 16 simulations.
- **Study 4, value-head errors.** Where the value head is confidently wrong, broken down by ply and by threat pattern.

**v0.4 Demo**
- Browser play showing move probabilities and value.
- CI parity checks:
  - The JavaScript network matches torch within 1e-4.
  - JavaScript search matches Python visit counts given the same seed and a stub network.

**v1.0**
- A report section per study, each with its question, setup, result and limits.
- A README table of the papers behind the work.
- Releases.

## Compute

- The machine has 4 cores and limited free memory, so free memory is checked before each long run.
- Long runs save a checkpoint every generation and can resume.
- At most 3 jobs run at once.
