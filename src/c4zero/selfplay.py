"""Self-play: games the search plays against itself, turned into training examples.

All unfinished games are searched together, one `run_mcts` call per move step, so the network
sees their leaves in batches. Each position played through becomes one example: its planes, the
share of root visits per column, and the game's result for the side to move there.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from c4zero.game import Position
from c4zero.mcts import Evaluator, run_mcts, select_move


@dataclass(frozen=True)
class SelfPlayData:
    planes: np.ndarray  # (N, 2, 6, 7) float32
    policy: np.ndarray  # (N, 7) float32, visit shares
    value: np.ndarray   # (N,) float32: 1 win, -1 loss, 0 draw, for the side to move
    moves: list[str]    # each game as a move string; examples are grouped game by game in this order


def play_games(evaluator: Evaluator, n_games: int, n_sims: int, rng: np.random.Generator, *,
               c_puct: float = 1.5, dirichlet_alpha: float | None = 1.0, noise_frac: float = 0.25,
               temperature_plies: int = 10, starts: list[str] | None = None) -> SelfPlayData:
    """Play games to the end. Moves are sampled from the visit counts while the board has fewer than
    `temperature_plies` stones, then the most-visited one is played. `starts`, if given, are the move
    strings to begin from, one game each, and replace `n_games`."""
    moves = list(starts) if starts is not None else [""] * n_games
    positions = [Position.from_moves(m) for m in moves]
    first_ply = [p.moves for p in positions]
    planes: list[list[np.ndarray]] = [[] for _ in moves]
    policy: list[list[np.ndarray]] = [[] for _ in moves]

    active = list(range(len(moves)))
    while active:
        visits = run_mcts([positions[g] for g in active], evaluator, n_sims, c_puct,
                          dirichlet_alpha, noise_frac, rng)
        for g, counts in zip(active, visits):
            pos = positions[g]
            planes[g].append(pos.to_planes())
            policy[g].append(counts / n_sims)
            col = select_move(counts, 1.0 if pos.moves < temperature_plies else 0.0, rng)
            positions[g] = pos.play(col)
            moves[g] += str(col + 1)
        active = [g for g in active if not positions[g].is_terminal()]

    value: list[float] = []
    for g, end in enumerate(positions):
        winner = (end.moves - 1) % 2 if end.last_player_won() else None
        for ply in range(first_ply[g], first_ply[g] + len(planes[g])):
            value.append(0.0 if winner is None else 1.0 if ply % 2 == winner else -1.0)

    return SelfPlayData(
        planes=np.stack([p for game in planes for p in game]),
        policy=np.stack([p for game in policy for p in game]).astype(np.float32),
        value=np.array(value, dtype=np.float32),
        moves=moves,
    )


def mirror(planes: np.ndarray, policy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The same examples seen in a mirror: columns reversed in the planes and in the policy."""
    return planes[..., ::-1].copy(), policy[..., ::-1].copy()
