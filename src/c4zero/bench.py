"""The solver-labelled benchmark: sampling positions, labelling every move, and the TSV file.

    python -m c4zero.bench label --band 10-19 --n 1000 --workers 3

appends labelled rows to bench/positions.tsv and resumes from whatever the file already holds.
"""
from __future__ import annotations

import argparse
import functools
import itertools
import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

from c4zero.game import CENTER_ORDER, WIDTH, Position

BANDS = {"4-9": (4, 9), "10-19": (10, 19), "20-29": (20, 29), "30+": (30, 41)}
DEFAULT_PATH = "bench/positions.tsv"
HEADER = "moves\tply\tscores\tflags"
# Sampling games cycle through uniform random play and the heuristic with 30% and 10% random moves.
EPSILONS = (1.0, 0.3, 0.1)

Scorer = Callable[[Position], list[int | None]]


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
               scorer: Scorer | None = None) -> int:
    """Append rows until the file holds n rows in the band. Returns the number of rows added."""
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
            rows = pool.map(job, batch) if pool else [job(m) for m in batch]
            for row in rows:
                if has_decision(row.scores) and have + added < n:
                    append_rows(path, [row])
                    added += 1
            if pool:
                print(f"{band}: {have + added}/{n} rows, {time.perf_counter() - start:.0f} s", flush=True)
    finally:
        if pool:
            pool.close()
            pool.join()
    return added


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m c4zero.bench")
    sub = parser.add_subparsers(dest="command", required=True)
    lab = sub.add_parser("label", help="append solver-labelled positions to the benchmark")
    lab.add_argument("--band", choices=list(BANDS), required=True)
    lab.add_argument("--n", type=int, required=True)
    lab.add_argument("--workers", type=int, default=3)
    lab.add_argument("--seed", type=int, default=0)
    lab.add_argument("--out", default=DEFAULT_PATH)
    args = parser.parse_args(argv)
    added = label_band(args.out, args.band, args.n, args.seed, args.workers)
    print(f"{args.band}: added {added} rows to {args.out}")


if __name__ == "__main__":
    main()
