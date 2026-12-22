"""The solver-labelled benchmark: sampling positions, labelling every move, and the TSV file.

    python -m c4zero.bench label --band 10-19 --n 1000 --workers 3

appends labelled rows to bench/positions.tsv and resumes from whatever the file already holds.
"""
from __future__ import annotations

import argparse
import functools
import itertools
import json
import multiprocessing
import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from c4zero.game import CENTER_ORDER, WIDTH, Position
from c4zero.mcts import Evaluator, RolloutEvaluator, run_mcts, select_move

BANDS = {"4-9": (4, 9), "10-19": (10, 19), "20-29": (20, 29), "30+": (30, 41)}
# Conversion games skip the 4-9 band: one perfect-solver move there averages about 19 s.
CONVERSION_MIN_PLY = 10
DEFAULT_PATH = "bench/positions.tsv"
HEADER = "moves\tply\tscores\tflags"
BATCH_TIMEOUT = 3600  # seconds one batch of positions may take, with workers, before the solver counts as stuck
# Sampling games cycle through uniform random play and the heuristic with 30% and 10% random moves.
EPSILONS = (1.0, 0.3, 0.1)

Scorer = Callable[[Position], list[int | None]]
Agent = Callable[[Position], int]


@dataclass(frozen=True)
class Row:
    moves: str
    ply: int
    scores: list[int | None]
    immediate_win: bool
    must_block: bool


def solver_scores(pos: Position) -> list[int | None]:
    from c4zero import solver

    return solver.move_scores(pos)


def _opponent_wins(pos: Position) -> list[int]:
    """Columns where the opponent would win if it were their turn."""
    swapped = Position(pos.current ^ pos.mask, pos.mask, pos.moves)
    return [c for c in CENTER_ORDER if swapped.is_winning_move(c)]


def heuristic_agent(pos: Position) -> int:
    """Win if possible, else block an immediate loss, else play the most central legal column."""
    for c in CENTER_ORDER:
        if pos.is_winning_move(c):
            return c
    threats = _opponent_wins(pos)
    if threats:
        return threats[0]
    return next(c for c in CENTER_ORDER if pos.can_play(c))


def has_decision(scores: list[int | None]) -> bool:
    return len({s for s in scores if s is not None}) > 1


def canonical_key(pos: Position) -> int:
    return min(pos.key(), pos.mirror().key())


def _candidates(band: tuple[int, int], seed: int, seen: set[int], max_games: int) -> Iterator[str]:
    """Unfinished positions in the band from varied play, each position or mirror image once.

    Stops after max_games games, so a band with too few distinct positions ends instead of looping.
    """
    lo, hi = band
    rng = random.Random(seed)
    for game in range(max_games):
        eps = EPSILONS[game % len(EPSILONS)]
        moves = _play_game(rng, eps, rng.randint(lo, hi))
        pos = Position.from_moves(moves)
        if pos.is_terminal():
            continue
        key = canonical_key(pos)
        if key in seen:
            continue
        seen.add(key)
        yield moves


def _play_game(rng: random.Random, eps: float, target: int) -> str:
    """Play from the empty board to `target` stones or the end of the game: each move is uniformly
    random with probability eps, else the heuristic's."""
    pos, moves = Position(), []
    while pos.moves < target and not pos.is_terminal():
        col = rng.choice(pos.legal_moves()) if rng.random() < eps else heuristic_agent(pos)
        pos = pos.play(col)
        moves.append(str(col + 1))
    return "".join(moves)


def _max_games(n: int) -> int:
    return 200 * n + 10_000


def sample_positions(band: tuple[int, int], n: int, seed: int, scorer: Scorer | None = None) -> list[str]:
    """n move strings in the band where at least two legal moves score differently."""
    scorer = scorer or solver_scores
    found: list[str] = []
    for moves in _candidates(band, seed, set(), _max_games(n)):
        if has_decision(scorer(Position.from_moves(moves))):
            found.append(moves)
            if len(found) == n:
                return found
    raise RuntimeError(f"found only {len(found)} of {n} positions in plies {band}")


def label(moves: str, scorer: Scorer | None = None) -> Row:
    pos = Position.from_moves(moves)
    return Row(
        moves=moves,
        ply=pos.moves,
        scores=(scorer or solver_scores)(pos),
        immediate_win=any(pos.is_winning_move(c) for c in range(WIDTH)),
        must_block=bool(_opponent_wins(pos)),
    )


def _format(row: Row) -> str:
    scores = ",".join("x" if s is None else str(s) for s in row.scores)
    flags = ",".join(f for f, on in (("win", row.immediate_win), ("block", row.must_block)) if on) or "-"
    return f"{row.moves}\t{row.ply}\t{scores}\t{flags}"


def _parse(line: str) -> Row:
    moves, ply, scores, flags = line.split("\t")
    flag_set = set() if flags == "-" else set(flags.split(","))
    return Row(
        moves=moves,
        ply=int(ply),
        scores=[None if s == "x" else int(s) for s in scores.split(",")],
        immediate_win="win" in flag_set,
        must_block="block" in flag_set,
    )


def append_rows(path: str | Path, rows: list[Row]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="\n") as f:
        if new:
            f.write(HEADER + "\n")
        for row in rows:
            f.write(_format(row) + "\n")
            f.flush()


def load_bench(path: str | Path = DEFAULT_PATH) -> list[Row]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if lines and lines[0] == HEADER:
        lines = lines[1:]
    return [_parse(line) for line in lines if line]


def band_of(ply: int) -> str:
    return next(name for name, (lo, hi) in BANDS.items() if lo <= ply <= hi)


def label_band(path: str | Path, band: str, n: int, seed: int = 0, workers: int = 3,
               scorer: Scorer | None = None, batch_timeout: float = BATCH_TIMEOUT) -> int:
    """Append rows until the file holds n rows in the band. Returns the number of rows added.

    With workers, a batch that takes longer than batch_timeout seconds raises TimeoutError and stops the workers."""
    path = Path(path)
    existing = load_bench(path) if path.exists() else []
    seen = {canonical_key(Position.from_moves(r.moves)) for r in existing}
    have = sum(band_of(r.ply) == band for r in existing)
    if have >= n:
        return 0
    job = functools.partial(label, scorer=scorer) if scorer else label
    candidates = _candidates(BANDS[band], seed, seen, _max_games(n))
    batch_size = max(1, workers) * 4
    added, start = 0, time.perf_counter()
    pool = Pool(workers) if workers > 1 else None
    try:
        while have + added < n:
            batch = list(itertools.islice(candidates, batch_size))
            if not batch:
                raise RuntimeError(f"band {band}: found only {have + added} of {n} positions")
            if pool:
                try:
                    rows = pool.map_async(job, batch).get(batch_timeout)
                except multiprocessing.TimeoutError:
                    raise TimeoutError(f"band {band}: {len(batch)} positions took over {batch_timeout:g} s, "
                                       f"so the solver is stuck or the timeout is too short") from None
            else:
                rows = [job(m) for m in batch]
            for row in rows:
                if has_decision(row.scores) and have + added < n:
                    append_rows(path, [row])
                    added += 1
            if pool:
                print(f"{band}: {have + added}/{n} rows, {time.perf_counter() - start:.0f} s", flush=True)
    finally:
        if pool:
            pool.terminate()  # a batch that finished leaves nothing running; one that timed out must not be waited for
            pool.join()
    return added


def random_agent(seed: int) -> Agent:
    rng = random.Random(seed)
    return lambda pos: rng.choice(pos.legal_moves())


def mcts_agent(evaluator: Evaluator, n_sims: int, seed: int) -> Agent:
    """Plays the most visited column after n_sims simulations, ties to the centre."""
    rng = np.random.default_rng(seed)

    def agent(pos: Position) -> int:
        visits = run_mcts([pos], evaluator, n_sims, rng=rng)
        return select_move(visits[0], 0, rng)

    return agent


def _outcome(score: int) -> int:
    """Win 1, draw 0, loss -1."""
    return (score > 0) - (score < 0)


def _best(row: Row) -> int:
    return max(s for s in row.scores if s is not None)


def accuracy(agent: Agent, rows: list[Row]) -> dict[str, dict[str, float | int]]:
    """Per band: the share of moves that keep the best outcome (value) and that keep the best score (exact)."""
    hits: dict[str, list[tuple[bool, bool]]] = {}
    for row in rows:
        col = agent(Position.from_moves(row.moves))
        score = row.scores[col] if 0 <= col < WIDTH else None
        if score is None:
            raise ValueError(f"agent chose illegal column {col} in {row.moves}")
        best = _best(row)
        hits.setdefault(band_of(row.ply), []).append((_outcome(score) == _outcome(best), score == best))
    return {
        band: {"value": sum(v for v, _ in h) / len(h), "exact": sum(e for _, e in h) / len(h), "n": len(h)}
        for band in BANDS
        if (h := hits.get(band))
    }


def calibration(evaluator: Evaluator, rows: list[Row], bins: int = 10) -> dict:
    """How close the evaluator's values are to the true outcomes (1 win, 0 draw, -1 loss for the side
    to move): mean squared error per band and overall, and a reliability table over equal value bins."""
    _, values = evaluator([Position.from_moves(r.moves) for r in rows])
    values = np.asarray(values, dtype=float)
    truth = np.array([_outcome(_best(r)) for r in rows], dtype=float)
    band = np.array([band_of(r.ply) for r in rows])
    error = (values - truth) ** 2
    mse = {name: float(error[band == name].mean()) for name in BANDS if (band == name).any()}
    which = np.clip(((values + 1) / 2 * bins).astype(int), 0, bins - 1)
    table = []
    for i in range(bins):
        inside = which == i
        n = int(inside.sum())
        table.append({"lo": -1 + 2 * i / bins, "hi": -1 + 2 * (i + 1) / bins, "n": n,
                      "predicted": float(values[inside].mean()) if n else None,
                      "outcome": float(truth[inside].mean()) if n else None})
    return {"mse": {**mse, "all": float(error.mean())}, "bins": table}


def _solver_move(pos: Position) -> int:
    from c4zero import solver

    best = solver.best_moves(pos)
    return next(c for c in CENTER_ORDER if c in best)


def _play_out(agent: Agent, pos: Position) -> int:
    """Final result for the side to move in pos, playing as the agent against the perfect solver."""
    sign = 1
    while True:
        col = agent(pos) if sign == 1 else _solver_move(pos)
        if not pos.can_play(col):
            raise ValueError(f"agent chose illegal column {col}")
        if pos.is_winning_move(col):
            return sign
        pos = pos.play(col)
        if pos.is_draw():
            return 0
        sign = -sign


def conversion(agent: Agent, rows: list[Row], max_positions: int, seed: int) -> dict[str, float | int | None]:
    """Share of won positions the agent wins, and of drawn positions it at least draws, against the solver."""
    rng = random.Random(seed)
    wins = [r for r in rows if _best(r) > 0]
    draws = [r for r in rows if _best(r) == 0]
    wins = rng.sample(wins, min(max_positions, len(wins)))
    draws = rng.sample(draws, min(max_positions, len(draws)))
    won = [_play_out(agent, Position.from_moves(r.moves)) == 1 for r in wins]
    held = [_play_out(agent, Position.from_moves(r.moves)) >= 0 for r in draws]
    return {
        "win_kept": sum(won) / len(won) if won else None,
        "draw_kept": sum(held) / len(held) if held else None,
        "n_win": len(won),
        "n_draw": len(held),
    }


def _first_per_band(rows: list[Row], limit: int | None) -> list[Row]:
    if limit is None:
        return rows
    taken: dict[str, int] = {}
    kept = []
    for row in rows:
        band = band_of(row.ply)
        if taken.get(band, 0) < limit:
            taken[band] = taken.get(band, 0) + 1
            kept.append(row)
    return kept


def _make_agent(name: str, sims: int, seed: int) -> Agent:
    if name == "random":
        return random_agent(seed)
    if name == "heuristic":
        return heuristic_agent
    return mcts_agent(RolloutEvaluator(seed), sims, seed)


def evaluate(name: str, bench_path: str | Path, out: str | Path, sims: int = 1000, limit: int | None = None,
             n_conversion: int = 200, seed: int = 0) -> dict:
    """Accuracy on the first `limit` rows of each band; conversion on a sample of all rows, the same for every agent."""
    rows = load_bench(bench_path)
    start = time.perf_counter()
    result: dict = {"agent": name, "sims": sims if name == "rollout" else None, "limit": limit, "seed": seed}
    result["accuracy"] = accuracy(_make_agent(name, sims, seed), _first_per_band(rows, limit))
    late = [r for r in rows if r.ply >= CONVERSION_MIN_PLY]
    result["conversion"] = conversion(_make_agent(name, sims, seed), late, n_conversion, seed) if n_conversion else None
    result["seconds"] = round(time.perf_counter() - start, 1)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m c4zero.bench")
    sub = parser.add_subparsers(dest="command", required=True)
    lab = sub.add_parser("label", help="append solver-labelled positions to the benchmark")
    lab.add_argument("--band", choices=list(BANDS), required=True)
    lab.add_argument("--n", type=int, required=True)
    lab.add_argument("--workers", type=int, default=3)
    lab.add_argument("--seed", type=int, default=0)
    lab.add_argument("--batch-timeout", type=float, default=BATCH_TIMEOUT,
                     help="seconds a batch of positions may take before the solver counts as stuck (with workers)")
    lab.add_argument("--out", default=DEFAULT_PATH)
    ev = sub.add_parser("eval", help="score an agent on the benchmark")
    ev.add_argument("--agent", choices=["random", "heuristic", "rollout"], required=True)
    ev.add_argument("--sims", type=int, default=1000)
    ev.add_argument("--limit", type=int, help="first N rows of each band")
    ev.add_argument("--conversion", type=int, default=200, help="won and drawn positions to play out; 0 skips")
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--bench", default=DEFAULT_PATH)
    ev.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "label":
        added = label_band(args.out, args.band, args.n, args.seed, args.workers, batch_timeout=args.batch_timeout)
        print(f"{args.band}: added {added} rows to {args.out}")
        return
    result = evaluate(args.agent, args.bench, args.out, args.sims, args.limit, args.conversion, args.seed)
    print(json.dumps(result["accuracy"]), json.dumps(result["conversion"]), f"{result['seconds']} s")


if __name__ == "__main__":
    main()
