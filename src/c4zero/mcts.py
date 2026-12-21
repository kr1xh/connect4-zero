"""PUCT tree search over many roots at once, with batched leaf evaluation."""
import random
from typing import Callable

import numpy as np

from c4zero.game import CENTER_ORDER, WIDTH, Position

# Priors (n, 7) and values (n,) in [-1, 1], each value from the side to move's point of view.
Evaluator = Callable[[list[Position]], tuple[np.ndarray, np.ndarray]]


def uniform_evaluator(positions: list[Position]) -> tuple[np.ndarray, np.ndarray]:
    n = len(positions)
    return np.full((n, WIDTH), 1 / WIDTH), np.zeros(n)


class RolloutEvaluator:
    """Uniform priors; the value is the result of one random playout for the side to move."""

    def __init__(self, seed: int):
        self.rng = random.Random(seed)

    def __call__(self, positions: list[Position]) -> tuple[np.ndarray, np.ndarray]:
        values = np.array([self._playout(p) for p in positions], dtype=float)
        return np.full((len(positions), WIDTH), 1 / WIDTH), values

    def _playout(self, pos: Position) -> float:
        sign = 1.0
        while legal := pos.legal_moves():
            col = self.rng.choice(legal)
            if pos.is_winning_move(col):
                return sign
            pos, sign = pos.play(col), -sign
        return 0.0


class _Node:
    """Child statistics live in the parent, from the point of view of the side to move here."""
    __slots__ = ("pos", "legal", "P", "N", "W", "children")

    def __init__(self, pos: Position):
        self.pos = pos
        self.legal = np.array([pos.can_play(c) for c in range(WIDTH)])
        self.P: np.ndarray | None = None
        self.N = np.zeros(WIDTH)
        self.W = np.zeros(WIDTH)
        self.children: list[_Node | None] = [None] * WIDTH

    def expand(self, priors: np.ndarray) -> None:
        p = np.where(self.legal, priors, 0.0)
        total = p.sum()
        self.P = p / total if total > 0 else self.legal / self.legal.sum()

    def select(self, c_puct: float) -> int:
        q = np.divide(self.W, self.N, out=np.zeros(WIDTH), where=self.N > 0)
        u = c_puct * self.P * np.sqrt(max(self.N.sum(), 1)) / (1 + self.N)
        return int(np.argmax(np.where(self.legal, q + u, -np.inf)))


def _terminal_value(pos: Position) -> float:
    return -1.0 if pos.last_player_won() else 0.0


def _backup(path: list[tuple[_Node, int]], value: float) -> None:
    # value is for the side to move at the leaf, which is the opponent of the last mover on the path.
    for node, col in reversed(path):
        value = -value
        node.N[col] += 1
        node.W[col] += value


def run_mcts(roots: list[Position], evaluator: Evaluator, n_sims: int, c_puct: float = 1.5,
             dirichlet_alpha: float | None = None, noise_frac: float = 0.25,
             rng: np.random.Generator | None = None) -> np.ndarray:
    """Visit counts per root, shape (len(roots), 7)."""
    if n_sims < 1:
        raise ValueError("run_mcts needs at least one simulation")
    if any(r.is_terminal() for r in roots):
        raise ValueError("run_mcts needs roots that are not finished")
    rng = rng if rng is not None else np.random.default_rng()
    trees = [_Node(r) for r in roots]
    priors, _ = evaluator(roots)
    for tree, p in zip(trees, priors):
        tree.expand(np.asarray(p, dtype=float))
        if dirichlet_alpha is not None:
            noise = np.zeros(WIDTH)
            noise[tree.legal] = rng.dirichlet([dirichlet_alpha] * int(tree.legal.sum()))
            tree.P = (1 - noise_frac) * tree.P + noise_frac * noise

    for _ in range(n_sims):
        pending: list[tuple[_Node, list[tuple[_Node, int]]]] = []
        for tree in trees:
            node, path = tree, []
            while True:
                col = node.select(c_puct)
                path.append((node, col))
                child = node.children[col]
                if child is None:
                    child = node.children[col] = _Node(node.pos.play(col))
                if child.pos.is_terminal():
                    _backup(path, _terminal_value(child.pos))
                    break
                if child.P is None:
                    pending.append((child, path))
                    break
                node = child
        if pending:
            priors, values = evaluator([leaf.pos for leaf, _ in pending])
            for (leaf, path), p, v in zip(pending, priors, values):
                leaf.expand(np.asarray(p, dtype=float))
                _backup(path, float(v))

    return np.array([t.N for t in trees], dtype=np.int64)


def select_move(visits: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    """Most-visited column at temperature 0 (ties go to the more central column), else sample visits^(1/T)."""
    visits = np.asarray(visits, dtype=float)
    if temperature == 0:
        top = visits.max()
        return next(c for c in CENTER_ORDER if visits[c] == top)
    weights = (visits / visits.max()) ** (1 / temperature)   # scaled first so a low temperature cannot overflow
    return int(rng.choice(WIDTH, p=weights / weights.sum()))
