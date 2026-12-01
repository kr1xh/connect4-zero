# Report

Each section asks one question, says how it was measured, gives the result and names its limits. Tables and figures are regenerated from saved results with `python -m experiments.<study> --replot`.

## 0. Baselines: how well do simple players play, by the solver's grading?

**Question.** Before any learning, what do random play, a one-ply heuristic and pure-rollout tree search score on the benchmark? These numbers are the floor the trained agent has to clear.

**Setup.**
- The benchmark is `bench/positions.tsv`: 3,500 positions, with every legal move scored by the solver (see the README).
- **Move accuracy.** Each agent picks one move in every position.
  - *Value accuracy* counts the move as right if it keeps the position's best outcome (win, draw or loss).
  - *Exact accuracy* counts it right only if it has the best score, so among winning moves it must win fastest, and among losing moves it must hold out longest.
- **Conversion.** From 200 won and 200 drawn positions at ply 10 or later, the agent plays to the end against the perfect solver. "Wins kept" is the share it wins; "draws held" is the share it doesn't lose. The 4–9 band is left out because one solver move there takes about 19 s. Every agent plays the same sampled positions (seed 0).
- The agents:
  - *Random*: a uniformly random legal move.
  - *One-ply heuristic*: win at once if it can, else block the opponent's immediate win, else play the most central legal column.
  - *Pure-rollout MCTS*: PUCT search with uniform priors and one random playout per leaf, 1,000 simulations per move, playing the most-visited move.

**Result.** Each band cell is value accuracy / exact accuracy, in %.

<!-- baselines:begin -->
| Agent | 4–9 | 10–19 | 20–29 | 30+ | Wins kept | Draws held | Minutes |
|---|---|---|---|---|---|---|---|
| Random | 57.6 / 25.0 | 61.0 / 26.8 | 62.5 / 33.3 | 58.0 / 40.1 | 30.0 | 15.0 | 0.5 |
| One-ply heuristic | 73.8 / 51.6 | 81.9 / 63.2 | 84.7 / 72.4 | 93.3 / 85.5 | 56.5 | 62.5 | 0.3 |
| Pure-rollout MCTS, 1,000 simulations | 81.4 / 63.8 | 93.3 / 80.2 | 97.5 / 92.9 | 100.0 / 96.6 | 88.0 | 84.0 | 30.6 |
<!-- baselines:end -->

![Value accuracy per band, and conversion against the solver](docs/figures/baselines.png)

- Rollout MCTS is the strongest baseline in every column. It keeps the best outcome in 93–100% of positions from ply 10 on, but only 81% at plies 4–9, where a random playout says little about a position 30 moves from its end.
- The one-ply heuristic gains most from the late bands, 74% at 4–9 against 93% at 30+, because late positions are often decided by a win or a block one move away.
- Random play already keeps the outcome in 58–63% of positions, since many positions have several moves of the same outcome class. Exact accuracy separates the agents more sharply: 25% for random against 64% for rollout MCTS at plies 4–9.
- Against perfect defence the gaps widen. Rollout MCTS converts 88% of won positions and holds 84% of draws; the heuristic manages 57% and 63%, and random play 30% and 15%.

The trained agent has to clear the rollout row: 81 / 64 at plies 4–9, and 88% wins kept, at 1,000 simulations a move.

**Limits.**
- The 4–9 band has 500 positions, the others 1,000, so its error bars are wider: about ±4 points at the 95% level against about ±3.
- Many late positions have an immediate win on the board: 34% at ply 30+ and 32% at 20–29. Any agent that takes immediate wins gets those right, which lifts the one-ply heuristic most.
- One seed per agent. Random play and the rollouts are stochastic, so a rerun with another seed moves the numbers by a point or two.
