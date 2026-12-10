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

## 2. Search versus network: how much does search add, and does that shrink as the net learns?

**Question.** A move comes from the net's raw policy and from the tree search around it. How much of the move quality does the search add, and does that share shrink as the net gets better?

**Setup.**
- Three checkpoints of the main run, chosen before any grading: generation 25 (the first big jump, 5,000 games), generation 232 (the middle) and generation 463 (the final net, 89,000 games).
- Each was graded on the whole benchmark with the raw policy (the legal column with the highest prior, no search) and with search at 25, 100, 400 and 1,600 simulations. The search is PUCT with the net's priors and values and no root noise. Zero simulations is the raw policy; search with no simulations would visit nothing.
- The final net was also played out against the perfect solver at 25, 100 and 400 simulations, on the same 200 won and 200 drawn positions as before. The 1,600-simulation conversion run was left out for time, about two hours a net.
- The rule for "the gain shrank" was set before grading. The gain is the search result minus the raw-policy result, in points. It counts as changed only if the gain at generation 463 differs from the gain at generation 25 by more than 2 standard errors. The standard error treats the four accuracies as independent, which is conservative because the same positions are graded each time. Anything smaller is "no clear change".
- Regenerate the figure and tables with `python -m experiments.study2 --name main --replot`.

**Result.** Each cell is value accuracy / exact accuracy, in %.

<!-- study2-accuracy:begin -->
| Checkpoint | Search | 4–9 | 10–19 | 20–29 | 30+ |
|---|---|---|---|---|---|
| Generation 25 | Raw policy | 78.0 / 52.4 | 73.6 / 42.0 | 73.6 / 47.8 | 71.2 / 54.2 |
| Generation 25 | 25 simulations | 81.4 / 56.4 | 83.8 / 57.0 | 90.0 / 71.4 | 93.6 / 84.9 |
| Generation 25 | 100 simulations | 85.4 / 62.0 | 88.0 / 65.0 | 93.8 / 80.5 | 97.1 / 91.0 |
| Generation 25 | 400 simulations | 86.2 / 65.0 | 90.3 / 71.3 | 95.5 / 86.5 | 98.9 / 93.7 |
| Generation 25 | 1,600 simulations | 87.4 / 67.4 | 92.7 / 77.3 | 96.9 / 90.6 | 99.4 / 94.6 |
| Generation 232 | Raw policy | 83.8 / 58.6 | 81.1 / 53.0 | 80.8 / 60.1 | 81.6 / 68.4 |
| Generation 232 | 25 simulations | 86.4 / 63.6 | 89.8 / 65.6 | 92.4 / 75.6 | 96.1 / 88.3 |
| Generation 232 | 100 simulations | 88.2 / 67.8 | 92.6 / 70.1 | 95.3 / 80.1 | 99.0 / 92.0 |
| Generation 232 | 400 simulations | 89.0 / 70.2 | 94.1 / 76.0 | 97.8 / 85.7 | 99.5 / 92.4 |
| Generation 232 | 1,600 simulations | 89.4 / 70.0 | 95.2 / 79.7 | 98.7 / 89.5 | 100.0 / 93.2 |
| Generation 463 | Raw policy | 84.0 / 61.2 | 84.9 / 62.2 | 85.0 / 64.6 | 85.1 / 71.4 |
| Generation 463 | 25 simulations | 89.0 / 67.6 | 92.1 / 71.6 | 93.4 / 77.8 | 96.5 / 88.2 |
| Generation 463 | 100 simulations | 90.2 / 71.0 | 94.6 / 76.1 | 95.7 / 81.8 | 98.3 / 90.4 |
| Generation 463 | 400 simulations | 92.2 / 74.2 | 95.8 / 79.9 | 97.3 / 85.2 | 99.0 / 90.8 |
| Generation 463 | 1,600 simulations | 91.6 / 73.6 | 95.8 / 81.9 | 98.5 / 87.8 | 99.6 / 91.5 |
<!-- study2-accuracy:end -->

![Value and exact accuracy against search simulations, one line per checkpoint, per ply band](docs/figures/search_vs_net.png)

Gain of search over the raw policy in value accuracy, in points, at generation 25 and at generation 463, and whether it changed:

<!-- study2-gain-value:begin -->
| Search | 4–9 | 10–19 | 20–29 | 30+ |
|---|---|---|---|---|
| 25 simulations | +3.4 → +5.0 (no clear change) | +10.2 → +7.2 (no clear change) | +16.4 → +8.4 (shrinks) | +22.4 → +11.4 (shrinks) |
| 100 simulations | +7.4 → +6.2 (no clear change) | +14.4 → +9.7 (shrinks) | +20.2 → +10.7 (shrinks) | +25.9 → +13.2 (shrinks) |
| 400 simulations | +8.2 → +8.2 (no clear change) | +16.7 → +10.9 (shrinks) | +21.9 → +12.3 (shrinks) | +27.7 → +13.9 (shrinks) |
| 1,600 simulations | +9.4 → +7.6 (no clear change) | +19.1 → +10.9 (shrinks) | +23.3 → +13.5 (shrinks) | +28.2 → +14.5 (shrinks) |
<!-- study2-gain-value:end -->

The same for exact accuracy:

<!-- study2-gain-exact:begin -->
| Search | 4–9 | 10–19 | 20–29 | 30+ |
|---|---|---|---|---|
| 25 simulations | +4.0 → +6.4 (no clear change) | +15.0 → +9.4 (no clear change) | +23.6 → +13.2 (shrinks) | +30.7 → +16.8 (shrinks) |
| 100 simulations | +9.6 → +9.8 (no clear change) | +23.0 → +13.9 (shrinks) | +32.7 → +17.2 (shrinks) | +36.8 → +19.0 (shrinks) |
| 400 simulations | +12.6 → +13.0 (no clear change) | +29.3 → +17.7 (shrinks) | +38.7 → +20.6 (shrinks) | +39.5 → +19.4 (shrinks) |
| 1,600 simulations | +15.0 → +12.4 (no clear change) | +35.3 → +19.7 (shrinks) | +42.8 → +23.2 (shrinks) | +40.4 → +20.1 (shrinks) |
<!-- study2-gain-exact:end -->

Conversion of the final net against the solver:

<!-- study2-conversion:begin -->
| Generation 463 | Wins kept | Draws held |
|---|---|---|
| Raw policy | 64.5 | 68.0 |
| 25 simulations | 81.0 | 72.5 |
| 100 simulations | 85.0 | 77.5 |
| 400 simulations | 89.0 | 79.5 |
<!-- study2-conversion:end -->

- Search adds a lot at every checkpoint. For the final net, 25 simulations lift value accuracy from 84.0–85.1% to 89.0–96.5%, wins kept from 64.5% to 81.0%, and draws held from 68.0% to 72.5%.
- Most of it arrives early. For the final net, 25 simulations give about 60% to 80% of the value gain that 1,600 simulations give. From 400 to 1,600 simulations the final net gains at most 1.2 points of value accuracy and 2.6 points of exact accuracy.
- The gain shrinks as the net learns at plies 10–19 (at 100, 400 and 1,600 simulations), 20–29 and 30+ (at every budget). At 1,600 simulations the value gain at plies 30+ falls from +28.2 to +14.5 points and at plies 20–29 from +23.3 to +13.5. The raw policy improved most in those bands, at 30+ from 71.2% to 85.1%, so there is less left for search to add.
- At plies 4–9 there is no clear change. The gain stays between +3 and +9 points of value accuracy and between +4 and +15 points of exact accuracy.
- Not part of the rule set beforehand: at 1,600 simulations the early net beats the final net on exact accuracy in the endgame, 94.6% against 91.5% at plies 30+ (more than 2 standard errors apart) and 90.6% against 87.8% at 20–29 (about 2 standard errors). The final net finds the best outcome more often, but with search it does not pick the fastest win or the longest defence more often. A possible reason is that the training target says win, draw or loss and nothing about speed. This study does not test that.
- The exact-accuracy gap to rollout search at plies 30+ (96.6%) does not close with more search for the final net: 90.8% at 400 simulations and 91.5% at 1,600. At this range the limit sits in the net's evaluations, not in the search budget.
- The 1,000-simulation grade from section 1 agrees with these runs. In 5 of 8 cells it lies between the 400 and 1,600 results, and in the other 3 it is outside by at most 0.6 points.

**Limits.**
- One run, one seed and three checkpoints, the middle one picked by a rule and not by its results.
- The verdict uses an unpaired standard error, which is conservative. A paired test on the same positions is sharper and could turn some "no clear change" cells into changes.
- Conversion is only for the final net, so the conversion gain cannot be compared across checkpoints.
- The budget is simulations per move, not time. The 1,600-simulation grades took about 30 minutes a net on the laptop.
- The net has 25k parameters and was not scaled up. The endgame result could differ for a larger net.
