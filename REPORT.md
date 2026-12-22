# Report

Each section asks one question, says how it was measured, gives the result and names its limits. Tables and figures are regenerated from saved results with `python -m experiments.<study> --replot`.

## Summary

- [Section 0, baselines](#0-baselines-how-well-do-simple-players-play-by-the-solvers-grading). Pure-rollout MCTS with 1,000 simulations is the strongest simple player. It keeps the best outcome in 93–100% of positions from ply 10 on, keeps 88% of won positions and holds 84% of draws. The one-ply heuristic manages 57% and 63%, and random play 30% and 15%.
- [Section 1, learning curve](#1-learning-curve-how-fast-does-self-play-training-improve-the-agent). The main run (464 generations, 89,088 games, about 6 hours) matches rollout search at equal simulations on conversion and, from ply 10 on, on value accuracy (the largest gap there is +2.3 points at plies 10–19, inside the 4.5-point grading line). It is ahead at plies 4–9 (+10.2 points of value accuracy) and behind on exact accuracy at plies 20–29 (−6.0) and 30+ (−5.1).
- [Section 2, search versus network](#2-search-versus-network-how-much-does-search-add-and-does-that-shrink-as-the-net-learns). Search adds a lot to the raw policy: for the final net, 25 simulations lift wins kept from 64.5% to 81.0%. The gain shrinks as the net learns in the middle and late plies (at 1,600 simulations the value gain at plies 30+ falls from +28.2 to +14.5 points), and the endgame gap to rollout search in exact accuracy stays open at 1,600 simulations (91.5% against 96.6% at plies 30+).
- [Section 3, Gumbel versus PUCT](#3-gumbel-versus-puct-self-play-at-small-budgets). At 2 and 4 simulations a move Gumbel trains a much better net than PUCT, by 10 to 40 points. At plies 30+, graded with the same 50-simulation PUCT search, it reaches 93.3% exact accuracy against 61.9% at 2 simulations. At 8 and 16 the gaps are within the swing of the curves.
- [Section 4, the value head](#4-where-the-value-head-is-wrong). The final net's value head makes a confident miss on 16.6% of positions, down from 19.9% at generation 25. Lost positions are the weak spot: 27.6% of them get a value of 0 or more, against 16.6% of won positions given 0 or less.

Limits that apply throughout: every run has one seed, so no gap has a measured spread between seeds. The net has 25k parameters and was never scaled up, so the endgame results could differ for a larger one. The 3,500 benchmark positions come from games of random and heuristic players, not from self-play, and the benchmark's error bars are about ±3 to ±4 points at 95%.

## 0. Baselines: how well do simple players play, by the solver's grading?

**Question.** Before any learning, what do random play, a one-ply heuristic and pure-rollout tree search score on the benchmark? These numbers are the floor the trained agent has to clear.

**Setup.**
- The benchmark is `bench/positions.tsv`: 3,500 positions, with every legal move scored by the solver (see the README).
- **Move accuracy.** Each agent picks one move in every position.
  - *Value accuracy* counts the move as right if it keeps the position's best outcome (win, draw or loss).
  - *Exact accuracy* counts it right only if it has the best score, so among winning moves it must win fastest, and among losing moves it must hold out longest.
- **Conversion.** From 200 won and 200 drawn positions at ply 10 or later, the agent plays to the end against the perfect solver. "Wins kept" is the share it wins; "draws held" is the share it doesn't lose. The 4–9 band is left out because one solver move there is slow and uneven: 21.6 s on average over 30 positions, which is about a minute at plies 4 and 5 (the slowest took 203 s), 8 s at ply 6 and about a second at plies 7 to 9 (cold solver, 5 positions timed at each ply). Every agent plays the same sampled positions (seed 0).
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
- Random play already keeps the outcome in 58–63% of positions, since many positions have several moves of the same outcome class: in 1,239 of the 3,500 rows every legal move has the best outcome, so any move counts as a hit on this measure. Exact accuracy separates the agents more sharply: 25% for random against 64% for rollout MCTS at plies 4–9.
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
- At 1,000 simulations, the same budget as the rollout baseline, the net is ahead at plies 4–9 on both value (+10.2 points) and exact accuracy (+9.2). It ties at plies 10–19 (value +2.3, exact +0.6, both inside the 4.5-point line), ties on value at 20 and later (+0.4 and −0.3), and is behind on exact accuracy at plies 20–29 (−6.0) and 30+ (−5.1). It keeps 89.5% of wins and holds 84.5% of draws against 88.0% and 84.0%, a tie at this sample size.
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
- The final net was also played out against the perfect solver at 25, 100 and 400 simulations, on the same 200 won and 200 drawn positions as before. The 1,600-simulation conversion run was left out for time. The 400-simulation one took about 21 minutes a net (1,667 s with the accuracy grade, 411 s of it the accuracy grade alone), and 10 timed games at 1,600 simulations took 9.7 s each, so it would take about an hour to an hour and a half a net.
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

## 3. Gumbel versus PUCT self-play at small budgets

**Question.** Self-play trains the net on what the search finds. With 2 simulations PUCT only splits two visits between the top two columns of the net's own prior, so its target has little to add. Gumbel AlphaZero (Danihelka et al., ICLR 2022) is built to improve the policy even then. At 2, 4, 8 and 16 simulations per move, which search trains the better net in the same time, and how does the answer change as the budget grows?

**Setup.**
- Eight nets trained from scratch, one for each search and budget. Everything else follows the main run: 24 filters, 2 blocks, 192 games and 100 training steps per generation, a window of 5 generations, learning rate 1e-3, seed 0. The one change is 4 self-play workers where the main run used 3, which plays more games a minute and is the same for all eight nets. In a 16-generation check with 2-simulation PUCT, 4 workers played 10% more games a minute than 3 counting training time, and 47% more counting self-play alone. That check is not in the release.
- Each net got 40 minutes of self-play and training, counted in awake time. The budget is time, so a slower search plays fewer games.
- PUCT is the main run's search: c_puct 1.5, Dirichlet noise (alpha 1, 25%) at the root, moves sampled from the visit counts for the first 10 plies and the most visited column after that, visit shares as the target. Gumbel uses noise scale 1, c_visit 50 and c_scale 0.1 (the mctx defaults), considers min(simulations, legal moves, 16) columns at the root, plays the Gumbel action without temperature or Dirichlet noise, and trains on the improved policy.
- The last generation of each net was graded on the whole benchmark three ways: the raw policy (no search), PUCT with 50 simulations (one yardstick for all eight nets), and the search it was trained with at its own budget. Every generation was also graded on the first 100 benchmark rows per ply band with the raw policy and PUCT 50; the curves are those grades, averaged over the four bands and smoothed over 5 generations.
- The benchmark has 500 rows at plies 4–9 and 1,000 in each other band, so a difference between two nets has a standard error of about 3 and 2 points. I call a difference larger than grading noise only beyond two standard errors, about 6 and 4.5 points. The plan said 2 points before the runs; that is one standard error, which is too loose. This covers the sampling of benchmark rows only. The spread between seeds is not measured. Within one run, the smoothed curves move over a range of 3 to 11 points (median 6) in the second half of training.
- Regenerate the figures and tables with `python -m experiments.study3 --replot`.

**Result.** Cells are value accuracy / exact accuracy, in %. Gumbel trains a much better net at 2 and 4 simulations, where the gaps are 10 to 40 points. At 8 it is ahead in the later plies and at 16 PUCT is ahead in the opening plies, but those gaps are about the size of the swing in the curves, so I do not call them settled.

![Accuracy of the nets during training against games played, PUCT 50 search above and raw policy below, one column per budget](docs/figures/study3_games.png)

![The same curves against minutes of self-play and training](docs/figures/study3_minutes.png)

Training health at the last generation. A game length near 10 plies and a value loss near 0 mean the games are short and the value head fits its targets almost perfectly. The games were not saved, so I did not count how many are repeats.

<!-- study3-health:begin -->
| Trained with | Simulations | Generations | Games | Game length | Value loss |
|---|---|---|---|---|---|
| PUCT | 2 | 427 | 81,984 | 10.1 | 0.000 |
| Gumbel | 2 | 349 | 67,008 | 29.2 | 0.788 |
| PUCT | 4 | 350 | 67,200 | 12.8 | 0.014 |
| Gumbel | 4 | 271 | 52,032 | 35.6 | 0.606 |
| PUCT | 8 | 293 | 56,256 | 11.6 | 0.293 |
| Gumbel | 8 | 150 | 28,800 | 28.9 | 0.752 |
| PUCT | 16 | 127 | 24,384 | 26.1 | 0.556 |
| Gumbel | 16 | 111 | 21,312 | 34.7 | 0.573 |
<!-- study3-health:end -->

Last generation graded with PUCT, 50 simulations, on the whole benchmark:

<!-- study3-search:begin -->
| Trained with | Simulations | Games | Minutes | 4–9 | 10–19 | 20–29 | 30+ |
|---|---|---|---|---|---|---|---|
| PUCT | 2 | 81,984 | 40.1 | 56.6 / 24.0 | 62.6 / 28.7 | 72.0 / 45.8 | 75.0 / 61.9 |
| Gumbel | 2 | 67,008 | 40.0 | 83.4 / 63.4 | 87.7 / 68.3 | 94.1 / 84.6 | 96.8 / 93.3 |
| PUCT | 4 | 67,200 | 40.1 | 69.4 / 38.4 | 69.5 / 37.7 | 83.3 / 63.2 | 82.3 / 68.5 |
| Gumbel | 4 | 52,032 | 40.1 | 80.0 / 48.6 | 86.8 / 65.0 | 93.9 / 78.6 | 97.6 / 91.7 |
| PUCT | 8 | 56,256 | 40.1 | 80.0 / 57.2 | 87.1 / 66.6 | 87.7 / 72.2 | 91.7 / 86.0 |
| Gumbel | 8 | 28,800 | 40.0 | 83.0 / 58.6 | 89.7 / 70.3 | 93.9 / 83.7 | 96.8 / 91.6 |
| PUCT | 16 | 24,384 | 40.2 | 84.4 / 63.2 | 89.0 / 66.2 | 92.7 / 78.5 | 96.3 / 90.6 |
| Gumbel | 16 | 21,312 | 40.0 | 77.6 / 48.6 | 87.6 / 63.6 | 90.9 / 78.2 | 96.7 / 92.0 |
<!-- study3-search:end -->

The same nets with no search, the raw policy:

<!-- study3-policy:begin -->
| Trained with | Simulations | Games | Minutes | 4–9 | 10–19 | 20–29 | 30+ |
|---|---|---|---|---|---|---|---|
| PUCT | 2 | 81,984 | 40.1 | 54.6 / 20.8 | 58.2 / 21.9 | 60.1 / 30.5 | 60.4 / 42.6 |
| Gumbel | 2 | 67,008 | 40.0 | 79.2 / 54.2 | 79.5 / 53.6 | 82.3 / 63.3 | 82.6 / 71.4 |
| PUCT | 4 | 67,200 | 40.1 | 64.8 / 31.2 | 61.3 / 24.9 | 65.6 / 38.7 | 62.4 / 42.1 |
| Gumbel | 4 | 52,032 | 40.1 | 74.8 / 41.6 | 75.4 / 46.0 | 78.8 / 55.5 | 80.3 / 67.1 |
| PUCT | 8 | 56,256 | 40.1 | 71.8 / 42.6 | 75.9 / 49.8 | 69.9 / 45.9 | 68.0 / 55.0 |
| Gumbel | 8 | 28,800 | 40.0 | 76.0 / 47.2 | 78.5 / 51.3 | 80.7 / 61.5 | 84.0 / 70.9 |
| PUCT | 16 | 24,384 | 40.2 | 82.2 / 58.6 | 77.1 / 48.8 | 74.1 / 51.9 | 76.4 / 61.3 |
| Gumbel | 16 | 21,312 | 40.0 | 74.4 / 43.2 | 75.9 / 43.6 | 74.3 / 50.7 | 78.1 / 63.9 |
<!-- study3-policy:end -->

Each net with the search it was trained with, at its training budget:

<!-- study3-own:begin -->
| Trained with | Simulations | Games | Minutes | 4–9 | 10–19 | 20–29 | 30+ |
|---|---|---|---|---|---|---|---|
| PUCT | 2 | 81,984 | 40.1 | 56.6 / 24.0 | 59.9 / 24.3 | 59.4 / 30.9 | 63.1 / 46.0 |
| Gumbel | 2 | 67,008 | 40.0 | 79.0 / 57.2 | 80.6 / 58.1 | 85.1 / 68.7 | 82.3 / 73.5 |
| PUCT | 4 | 67,200 | 40.1 | 68.6 / 38.8 | 66.7 / 34.6 | 69.5 / 46.3 | 71.3 / 52.6 |
| Gumbel | 4 | 52,032 | 40.1 | 76.2 / 45.8 | 81.3 / 56.7 | 86.4 / 70.4 | 91.0 / 84.3 |
| PUCT | 8 | 56,256 | 40.1 | 75.0 / 50.6 | 81.6 / 58.2 | 80.9 / 60.2 | 83.5 / 75.1 |
| Gumbel | 8 | 28,800 | 40.0 | 77.0 / 50.0 | 84.4 / 63.8 | 89.1 / 75.3 | 93.1 / 86.7 |
| PUCT | 16 | 24,384 | 40.2 | 84.0 / 62.0 | 86.1 / 61.3 | 88.1 / 69.4 | 93.0 / 84.9 |
| Gumbel | 16 | 21,312 | 40.0 | 77.8 / 48.2 | 82.9 / 58.4 | 89.3 / 74.6 | 92.4 / 87.5 |
<!-- study3-own:end -->

Each pair at the last generation both reached, so both had seen the same number of games. These are the curve values (exact accuracy, mean of the four bands, smoothed over 5 generations), not the whole-benchmark grade:

<!-- study3-common:begin -->
| Simulations | Generation | Games | PUCT-trained, raw policy | Gumbel-trained, raw policy | PUCT-trained, PUCT 50 | Gumbel-trained, PUCT 50 |
|---|---|---|---|---|---|---|
| 2 | 348 | 67,008 | 25.9 | 61.8 | 38.4 | 76.7 |
| 4 | 270 | 52,032 | 31.3 | 55.6 | 50.4 | 71.9 |
| 8 | 149 | 28,800 | 49.4 | 56.7 | 73.5 | 74.3 |
| 16 | 110 | 21,312 | 59.6 | 54.0 | 76.0 | 71.2 |
<!-- study3-common:end -->

- At 2 and 4 simulations the Gumbel net is better in every cell of the PUCT 50 and raw-policy tables, by at least 10 points on both measures. At plies 30+ the exact accuracy with PUCT 50 is 93.3% against 61.9% (2 simulations) and 91.7% against 68.5% (4); with the raw policy it is 71.4% against 42.6% and 67.1% against 42.1%.
- PUCT collapsed at 2 and 4 simulations. Its games shrank to 10.1 and 12.8 plies and the value loss reached 0.000 and 0.014, so the net predicted its own games almost perfectly and the targets said little new. At 2 simulations the PUCT 50 curve falls from 59.8% at generation 0 to 33.8% at the last generation, so training made the net worse. One possible reason is that visit shares over two or four visits stay close to the net's own prior, so the target cannot move the net away from what it already believes. This study does not test that.
- At 8 simulations there is no difference beyond grading noise at plies 4–9 and 10–19 with PUCT 50. Gumbel is ahead in exact accuracy at plies 20–29 (83.7% against 72.2%) and 30+ (91.6% against 86.0%), and on the raw policy at those two bands (61.5% against 45.9% and 70.9% against 55.0%), by more than grading noise but within the swing of the curves. PUCT at 8 simulations was starting to shrink its games (11.6 plies, value loss 0.293).
- At 16 simulations PUCT catches up and is ahead in exact accuracy in the opening plies: at plies 4–9, 63.2% against 48.6% with PUCT 50 and 58.6% against 43.2% with the raw policy. At 10–19 the raw policy gap is 5.2 points in its favour, just past the grading line; everything else is level. The final grade is one snapshot of a curve that moves by several points, so this is a hint, not a verdict. Neither run collapsed (game length 26.1 and 34.7, value loss 0.56 and 0.57). The Gumbel curve peaks near 10,000 games and drifts down afterwards; why is not known.
- With the search each net was trained with, Gumbel is ahead at plies 30+ at every budget (73.5% against 46.0%, 84.3% against 52.6%, 86.7% against 75.1%, 87.5% against 84.9%), but the last gap is within noise. At plies 4–9 and 16 simulations PUCT is ahead (62.0% against 48.2%).
- Equal games give the same picture as equal time. Gumbel played 0.82, 0.77, 0.51 and 0.87 times as many games as PUCT at 2, 4, 8 and 16 simulations, but its games were on average 2.3, 2.3, 2.3 and 1.1 times longer over the run (2.9, 2.8, 2.5 and 1.3 times at the last generation), so it saw 1.88, 1.76, 1.16 and 0.97 times as many positions.

**Limits.**
- One seed per configuration, and one last-generation snapshot per net. The 2 and 4 simulation gaps (10 to 40 points) are larger than the swing in the curves, which for those four nets is a range of 3 to 10 points in the second half of training. The 8 and 16 simulation gaps are not, and with one seed I cannot say whether they would repeat. The PUCT shrinking of games at 2, 4 and 8 simulations points to the search and not the seed, but no run was repeated.
- 40 minutes and a 25k-parameter net. Neither search was tuned for low budgets: PUCT keeps the main run's constants, and Gumbel keeps the mctx constants. A c_scale of 1.0, the paper's setting for Go and chess, was not tried and could change the Gumbel result at 16 simulations.
- PUCT with 50 simulations is the common yardstick and could favour nets trained with PUCT. Gumbel still wins at 2, 4 and 8 simulations, and the raw-policy and own-search tables do not depend on it.
- The curves use 400 benchmark rows per generation and are noisy; the tables use the whole benchmark.
- `s3-gumbel-2` was stopped once by a laptop restart (at generation 298 of 349) and resumed from its checkpoint; the awake clock kept the 40 minutes honest. Earlier starts were discarded and kept aside: `s3-puct-2` three times (slowed by other work on the laptop, ended by an 11-hour sleep inside a generation, and 3 workers instead of 4) and `s3-gumbel-2` once (3 workers).

## 4. Where the value head is wrong

**Question.** The value head says how likely the side to move is to win, from -1 (loss) to 1 (win). Where is it confidently wrong, and does that depend on the ply or on the threats on the board?

**Setup.**
- Three checkpoints of the main run, the same as in section 2: generations 25, 232 and 463. The raw value head, with no search, was applied to all 3,500 benchmark positions (500 at plies 4–9 and 1,000 in each other band). The truth is the solver outcome for the side to move: win 1, draw 0, loss -1. Of the positions, 59.6% are won, 16.3% drawn and 24.1% lost.
- A confident miss is an error of at least 1.0: the net gives a won position a value of 0 or less, or a lost position a value of 0 or more. A draw can never be a confident miss at this threshold, so the mean squared error (MSE) is shown too. A head that always answers 0 scores an MSE of 0.837 (section 1).
- Threat patterns come from the board and were fixed before grading. "Immediate win" and "must block" are the benchmark flags. The must-block flag looks at the opponent's threats only, so 407 of its 1,046 rows also give the mover an immediate win and need no block. A hidden threat is an empty cell that cannot be played yet where a side would complete four in a row. Rows are numbered 1 to 6 from the bottom, and odd means 1, 3 and 5. The mover is the side to move. A position can carry several tags, so the tag rows overlap; "no threat" means none of the other six.
- The rule and three hypotheses were written down before grading. A tag counts as higher or lower only if its miss rate is more than 2 standard errors from the net's overall rate and it has at least 30 rows. H1: rows with an immediate win or a must-block have the lowest miss rate. H2: hidden threats have a higher miss rate than "no threat". H3: misses fall with training and are highest at plies 10–19.
- Three things were added after grading, because a review of the first results found problems: the table by true outcome, a second test of each tag against the miss rate its mix of won, drawn and lost rows would give, and the speed split inside one ply (the first version split a whole band, which mixes plies). The checkpoint comparisons below are two-sample comparisons of rates that I chose after grading.
- Regenerate the figure and tables with `python -m experiments.study4 --name main`.

**Result.** Cells are MSE / confident misses in %, unless the caption says otherwise.

![Confident misses by ply band, reliability of the value head, and confident misses by threat pattern](docs/figures/study4.png)

By checkpoint and ply band:

<!-- study4-bands:begin -->
| Checkpoint | 4–9 | 10–19 | 20–29 | 30+ | All |
| --- | --- | --- | --- | --- | --- |
| Generation 25 | 0.575 / 19.0 | 0.645 / 21.8 | 0.695 / 21.3 | 0.570 / 16.9 | 0.628 / 19.9 |
| Generation 232 | 0.466 / 14.2 | 0.623 / 20.9 | 0.623 / 19.2 | 0.517 / 16.3 | 0.570 / 18.1 |
| Generation 463 | 0.481 / 15.6 | 0.555 / 17.7 | 0.566 / 17.5 | 0.510 / 15.0 | 0.535 / 16.6 |
<!-- study4-bands:end -->

By the true outcome of the position (a draw has no misses at this threshold):

<!-- study4-outcomes:begin -->
| Checkpoint | Won | Drawn | Lost |
| --- | --- | --- | --- |
| Generation 25 | 0.590 / 19.7 | 0.305 / – | 0.940 / 33.8 |
| Generation 232 | 0.511 / 16.9 | 0.257 / – | 0.928 / 33.5 |
| Generation 463 | 0.488 / 16.6 | 0.322 / – | 0.793 / 27.6 |
<!-- study4-outcomes:end -->

Final net by threat pattern. "Expected" is the miss rate the tag's mix of won and lost rows would give if each outcome were missed at its overall rate. "Against all" is the rule set beforehand; "against expected" was added after grading:

<!-- study4-patterns:begin -->
| Pattern | Rows | Won % | Lost % | MSE | Confident misses % | Expected from outcome mix % | Against all | Against expected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All rows | 3500 | 59.6 | 24.1 | 0.535 | 16.6 | 16.6 | – | – |
| immediate win | 846 | 100.0 | 0.0 | 0.467 | 15.4 | 16.6 | level | level |
| must block | 1046 | 56.3 | 23.3 | 0.593 | 18.4 | 15.8 | level | higher |
| mover odd threat | 723 | 71.8 | 14.9 | 0.427 | 12.3 | 16.1 | lower | lower |
| mover even threat | 981 | 66.3 | 22.6 | 0.519 | 16.4 | 17.3 | level | level |
| opponent odd threat | 756 | 52.0 | 36.0 | 0.714 | 22.0 | 18.6 | higher | higher |
| opponent even threat | 1093 | 55.4 | 30.8 | 0.616 | 19.4 | 17.7 | higher | level |
| no threat | 1027 | 55.2 | 25.2 | 0.478 | 14.5 | 16.2 | level | level |
<!-- study4-patterns:end -->

Final net, confident misses in % by pattern and ply band, with the row count in brackets. A cell under 30 rows shows no rate. This table is descriptive: it is not tested and not adjusted for the outcome mix:

<!-- study4-cross:begin -->
| Pattern | 4–9 | 10–19 | 20–29 | 30+ |
| --- | --- | --- | --- | --- |
| immediate win | – (17) | 14.0 (171) | 18.6 (317) | 13.5 (341) |
| must block | 21.4 (42) | 24.4 (213) | 20.3 (369) | 13.3 (422) |
| mover odd threat | – (0) | 12.3 (65) | 11.8 (314) | 12.8 (344) |
| mover even threat | – (2) | 11.9 (135) | 18.7 (374) | 16.0 (470) |
| opponent odd threat | – (0) | 16.0 (81) | 25.9 (321) | 19.8 (354) |
| opponent even threat | – (2) | 20.0 (210) | 21.0 (400) | 17.7 (481) |
| no threat | 15.1 (444) | 15.9 (434) | 8.2 (97) | 9.6 (52) |
<!-- study4-cross:end -->

Final net, the mean value of fast wins minus slow wins, and of fast losses minus slow losses, compared inside one ply and averaged over the plies of a band (weighted by the rows compared; plies with fewer than 2 fast or 2 slow rows are skipped). A solver score ends at an absolute move number, so inside one ply a larger score means a faster end. Fast is above the median size of the score in that ply and slow is below it. The standard error treats rows as independent:

<!-- study4-speed:begin -->
| Outcome | Band | Fast n | Slow n | Difference, fast minus slow |
| --- | --- | --- | --- | --- |
| win | 4–9 | 112 | 107 | 0.442 ± 0.056 |
| win | 10–19 | 275 | 282 | 0.203 ± 0.045 |
| win | 20–29 | 139 | 132 | 0.027 ± 0.063 |
| win | 30+ | 21 | 12 | 0.071 ± 0.209 |
| loss | 4–9 | 48 | 55 | -0.392 ± 0.097 |
| loss | 10–19 | 124 | 90 | -0.232 ± 0.084 |
| loss | 20–29 | 93 | 93 | -0.185 ± 0.096 |
| loss | 30+ | 52 | 45 | -0.187 ± 0.134 |
<!-- study4-speed:end -->

- Misses fall with training: 19.9%, 18.1% and 16.6% overall, and MSE 0.628, 0.570 and 0.535. The fall from generation 25 to 463 is 3.3 points, about 3.6 standard errors. By the same comparison it is clear at plies 10–19 (2.3) and 20–29 (2.2) and not at plies 4–9 (1.4) and 30+ (1.2). The final MSE matches section 1.
- H3 held only in part. Misses fell with training, but the peak at plies 10–19 is clear only for generation 232 (20.9%, against 14.2% at plies 4–9 and 16.3% at 30+, 3.3 and 2.6 standard errors). The final net is flat across bands within noise: 15.6%, 17.7%, 17.5% and 15.0%.
- Lost positions are the weak spot. The final net gives 27.6% of lost positions a value of 0 or more, against 16.6% of won positions given 0 or less; for generation 25 it is 33.8% against 19.7%. The reliability panel agrees: when the final net predicts about -0.9 the mean true outcome is -0.49 (413 positions), and when it predicts 0.95 the mean is 0.85. The curve is flatter than the diagonal at both ends, much more on the loss side.
- That matters for the patterns, because a tag full of lost positions looks worse with no threat effect at all. Opponent hidden threats are such a tag: 36.0% of the opponent-odd rows and 30.8% of the opponent-even rows are lost, against 24.1% overall.
- H1 failed. Immediate win rows miss 15.4% and are level with the overall 16.6%; all of them are won, so that is also the rate their mix gives. Must-block rows miss 18.4%, level with the overall rate and higher than the 15.8% their mix gives. The lowest rate is mover odd threat at 12.3%.
- H2 held for one pattern. Against the overall rate, the opponent's hidden threats are higher: odd 22.0% (756 rows) and even 19.4% (1,093 rows). Against the rate their mix gives, only odd stays higher (22.0% against 18.6%); even is level (19.4% against 17.7%), so most of its excess is the outcome mix. The mover's own hidden threats are not higher: odd is lower both ways (12.3% against 16.1% expected) and even is level. "No threat" at 14.5% is level.
- The cross table shows the mover's odd threat near 12% in every band (12.3%, 11.8% and 12.8%). 878 of the 1,027 "no threat" rows are at plies 4–19, so its rate and the ply are mixed.
- Speed: inside one ply the final net gives fast wins a higher value than slow wins by 0.44 ± 0.06 at plies 4–9 and 0.20 ± 0.05 at 10–19, and the difference is not clear at 20–29 (0.03 ± 0.06) or 30+ (0.07 ± 0.21, from 21 fast and 12 slow rows). Fast losses get a lower value by 0.39 ± 0.10 and 0.23 ± 0.08 at the same two bands, and by 0.19 ± 0.10 and 0.19 ± 0.13 after that. So the output varies with how quickly the game ends in the opening and middle plies, although the training target says only win, draw or loss. A faster end may also be a more forced position that the net is surer of. This does not explain the endgame result of section 2, since the clear differences are not at plies 30+.

**Limits.**
- One run and one seed per checkpoint. The 2-standard-error tests treat rows as independent, but the same positions are graded for every net and the tags overlap, so the comparisons between tags are not independent evidence.
- The expected rate corrects for the outcome mix only. Ply, and anything else that differs between tags, is not corrected for.
- The benchmark positions come from games of random and heuristic players, not from self-play, so these errors are on positions unlike the training positions.
- The tags are my definitions. They do not separate the first and the second player, which the classic odd and even threat rules depend on, so I make no claim about that theory.
- Only the raw value head was graded. The values a search backs up could differ.
- A draw cannot be a confident miss at the 1.0 threshold; the MSE is the only draw measure here.
