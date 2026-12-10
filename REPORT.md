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

## 1. Learning curve: how fast does self-play training improve the agent?

**Question.** As the net trains on its own games, how do its move accuracy, conversion against the solver and value error change, and where does it end up next to the rollout baseline?

**Setup.**
- One training run, `main`, with the settings the pilot kept: a residual net with 24 filters and 2 blocks (25k parameters), 192 self-play games of 50 simulations per generation on 3 worker processes, then 100 training steps (AdamW, learning rate 1e-3, batch 256) on the last 5 generations of games. There is no gating: every net is kept.
- The run stopped at its time budget: 464 generations, 89,088 games and 2.6 million positions in 320 minutes of self-play and training (279 and 41), about 6 hours on the laptop.
- Afterwards every 25th generation and the last one (20 nets) were graded on the whole benchmark. *Move accuracy* uses search with 50 simulations, as in training. *Value error* is the mean squared error of the value head against the true outcome. *Conversion* uses the same 200 won and 200 drawn positions the baselines played. The last net was also graded with 1,000 simulations, the rollout baseline's budget. Before that grade ran, the rule was set: a gap counts as a win or a loss only if it is larger than about two standard errors of the band; anything smaller is a tie.
- Regenerate the figure and table with `python -m experiments.learning_curve --name main --replot --compare eval-1000`.

**Result.** Each band cell is value accuracy / exact accuracy, in %.

<!-- study1:begin -->
| Player | 4–9 | 10–19 | 20–29 | 30+ | Wins kept | Draws held |
|---|---|---|---|---|---|---|
| Pure-rollout MCTS, 1,000 simulations | 81.4 / 63.8 | 93.3 / 80.2 | 97.5 / 92.9 | 100.0 / 96.6 | 88.0 | 84.0 |
| Trained net, 50 simulations | 89.2 / 69.2 | 93.9 / 74.7 | 94.6 / 80.2 | 97.9 / 89.9 | 83.0 | 75.5 |
| Trained net, 1,000 simulations | 91.6 / 73.0 | 95.6 / 80.8 | 97.9 / 86.9 | 99.7 / 91.5 | 89.5 | 84.5 |
<!-- study1:end -->

![Learning curve of the main run: accuracy per ply band, conversion and value error against games played](docs/figures/learning_curve.png)

- Most of the gain comes early. At plies 4–9 value accuracy rises from 70.8% to 83.6% in 25 generations (5,000 games, 15 minutes), already above the baseline's 81.4%, and has stayed between 86% and 90% since generation 50.
- Later positions improve more slowly. At plies 10–19 the net passes the baseline's 93.3% only at generation 375 (72,000 games). At plies 20–29 and 30+ it ends at 94.6% and 97.9% with 50 simulations, against 97.5% and 100% for rollout search with 1,000.
- Conversion climbs to about 85% of wins kept by generation 175 and stays between 82% and 87% after generation 150. Draws held move between 72% and 83% after generation 25. With 200 positions each, one grade moves by about 3 points, so these wiggles are noise.
- Value error falls from 0.923 to 0.535. A head that always answers 0 scores 0.837. It was still falling slowly, from 0.61 at generation 300.
- The raw policy, with no search, goes from 58–64% to 84–85% value accuracy in every band, well below the search numbers.
- At 50 simulations the net is ahead of random play and of the one-ply heuristic in every column of section 0.
- At 1,000 simulations, the same budget as the rollout baseline, the net is ahead at plies 4–9 on both value (+10.2 points) and exact accuracy (+9.2). It ties at plies 10–19, ties on value at 20 and later, and is behind on exact accuracy at plies 20–29 (−6.0) and 30+ (−5.1). It keeps 89.5% of wins and holds 84.5% of draws against 88.0% and 84.0%, a tie at this sample size.
- More search helped more than more training. From generation 100 to 463 the 50-simulation accuracy at plies 4–9 did not move (89.4% and 89.2%). Raising the final net from 50 to 1,000 simulations adds 2.4 points there, 6.7 points of exact accuracy at plies 20–29, and 6.5 points of wins kept.

The trained agent therefore matches rollout search on value accuracy and conversion at equal simulations, is clearly better in the opening, and still picks the fastest win or longest defence less often in the endgame.

**Limits.**
- One run with one seed, and the curve has 20 points. The benchmark's error bars from section 0 apply (about ±3 to ±4 points at 95%), and conversion samples of 200 give about ±5.
- The 1,000-simulation grade is of one net. The baseline's conversion also used one seed.
- The net has 25k parameters and was not scaled up, so the endgame gap in exact moves could come from the net's size or from too little training. This run cannot tell which.
- Time counts self-play and training, not grading. Generations slowed from about 30 to about 40 seconds as games grew longer, from 21 to 26 plies on average.
