"""Gumbel AlphaZero search pieces after Danihelka et al. 2022, checked against DeepMind's mctx.
Pure helpers over per-node arrays of shape (7,): prior, q (side to move's view), visits and a legal mask,
and run_gumbel, the batched root search built on them.
visit_schedule follows the schedule in DeepMind's mctx (Apache-2.0), which the paper does not spell out.
"""
import math

import numpy as np

from c4zero.game import CENTER_ORDER, WIDTH, Position
from c4zero.mcts import Evaluator, _backup, _Node, _terminal_value

_EPS = 1e-12


def visit_schedule(m: int, n_sims: int) -> tuple[int, ...]:
    """Sequential Halving: the visit count the root action chosen at each simulation must currently have."""
    if m <= 1:
        return tuple(range(n_sims))
    phases = math.ceil(math.log2(m))
    visits, considered, seq = [0] * m, m, []
    while len(seq) < n_sims:
        for _ in range(max(1, int(n_sims / (phases * considered)))):
            seq.extend(visits[:considered])
            for i in range(considered):
                visits[i] += 1
        considered = max(2, considered // 2)
    return tuple(seq[:n_sims])


def mixed_value(v_raw: float, prior: np.ndarray, q: np.ndarray, visits: np.ndarray, legal: np.ndarray) -> float:
    """Network value blended with the prior-weighted mean q of the visited actions."""
    seen = legal & (visits > 0)
    if not seen.any():
        return float(v_raw)
    p = np.maximum(prior[seen], _EPS)
    wq = (p * q[seen]).sum() / p.sum()
    n = visits[legal].sum()
    return float((v_raw + n * wq) / (n + 1))


def scaled_completed_q(v_raw: float, prior: np.ndarray, q: np.ndarray, visits: np.ndarray, legal: np.ndarray,
                       c_visit: float = 50.0, c_scale: float = 0.1) -> np.ndarray:
    """Q with unvisited actions filled by the mixed value, min-max scaled over legal actions, then sigma-scaled."""
    completed = np.where(visits > 0, q, mixed_value(v_raw, prior, q, visits, legal))[legal]
    unit = (completed - completed.min()) / max(completed.max() - completed.min(), 1e-8)
    out = np.zeros(WIDTH)
    out[legal] = unit * (c_visit + visits[legal].max()) * c_scale
    return out


def improved_policy(prior: np.ndarray, scaled_q: np.ndarray, legal: np.ndarray) -> np.ndarray:
    """Softmax over legal columns of log prior + scaled q; zero elsewhere."""
    logits = np.log(np.maximum(prior[legal], _EPS)) + scaled_q[legal]
    e = np.exp(logits - logits.max())
    out = np.zeros(WIDTH)
    out[legal] = e / e.sum()
    return out


def interior_action(prior: np.ndarray, v_raw: float, q: np.ndarray, visits: np.ndarray, legal: np.ndarray,
                    c_visit: float = 50.0, c_scale: float = 0.1) -> int:
    """Non-root selection: the action whose visit share lags furthest behind the improved policy."""
    pi = improved_policy(prior, scaled_completed_q(v_raw, prior, q, visits, legal, c_visit, c_scale), legal)
    score = np.where(legal, pi - visits / (1 + visits[legal].sum()), -np.inf)
    best = score.max()
    return next(c for c in CENTER_ORDER if legal[c] and score[c] >= best - 1e-9)


class _GNode(_Node):
    """A search node that also keeps the raw network value of its position."""
    __slots__ = ("v",)

    def __init__(self, pos: Position):
        super().__init__(pos)
        self.v = 0.0


def _q(node: _GNode) -> np.ndarray:
    return np.divide(node.W, node.N, out=np.zeros(WIDTH), where=node.N > 0)


def _best(score: np.ndarray, allowed: np.ndarray) -> int:
    """Highest score among allowed columns; ties within 1e-9 go to the more central one."""
    top = score[allowed].max()
    return next(c for c in CENTER_ORDER if allowed[c] and score[c] >= top - 1e-9)


def _root_score(node: _GNode, g: np.ndarray, logits: np.ndarray, c_visit: float, c_scale: float) -> np.ndarray:
    return g + logits + scaled_completed_q(node.v, node.P, _q(node), node.N, node.legal, c_visit, c_scale)


def _search(roots: list[Position], evaluator: Evaluator, n_sims: int, *, max_considered: int = 16,
            c_visit: float = 50.0, c_scale: float = 0.1, gumbel_scale: float = 1.0,
            rng: np.random.Generator | None = None) -> tuple[list[_GNode], np.ndarray]:
    """Sequential-halving search at every root; returns the root nodes and the Gumbel noise (R, 7)."""
    if n_sims < 1:
        raise ValueError("n_sims must be at least 1: 0 simulations is the raw policy, not a search")
    if any(r.is_terminal() for r in roots):
        raise ValueError("run_gumbel needs roots that are not finished")
    rng = rng if rng is not None else np.random.default_rng()
    trees = [_GNode(r) for r in roots]
    priors, values = evaluator(roots)
    for tree, p, v in zip(trees, priors, values):
        tree.expand(np.asarray(p, dtype=float))
        tree.v = float(v)
    g = gumbel_scale * rng.gumbel(size=(len(roots), WIDTH))
    logits = [np.log(np.maximum(t.P, _EPS)) for t in trees]
    ms = [min(max_considered, int(t.legal.sum()), n_sims) for t in trees]
    schedules = {m: visit_schedule(m, n_sims) for m in set(ms)}
    plan = [schedules[m] for m in ms]

    for k in range(n_sims):
        pending: list[tuple[_GNode, list[tuple[_GNode, int]]]] = []
        for i, tree in enumerate(trees):
            eligible = tree.legal & (tree.N == plan[i][k])
            col = _best(_root_score(tree, g[i], logits[i], c_visit, c_scale), eligible)
            node, path = tree, []
            while True:
                path.append((node, col))
                child = node.children[col]
                if child is None:
                    child = node.children[col] = _GNode(node.pos.play(col))
                if child.pos.is_terminal():
                    _backup(path, _terminal_value(child.pos))
                    break
                if child.P is None:
                    pending.append((child, path))
                    break
                node = child
                col = interior_action(node.P, node.v, _q(node), node.N, node.legal, c_visit, c_scale)
        if pending:
            priors, values = evaluator([leaf.pos for leaf, _ in pending])
            for (leaf, path), p, v in zip(pending, priors, values):
                leaf.expand(np.asarray(p, dtype=float))
                leaf.v = float(v)
                _backup(path, leaf.v)
    return trees, g


def run_gumbel(roots: list[Position], evaluator: Evaluator, n_sims: int, *, max_considered: int = 16,
               c_visit: float = 50.0, c_scale: float = 0.1, gumbel_scale: float = 1.0,
               rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Chosen column (R,) and improved policy (R, 7) per root."""
    trees, g = _search(roots, evaluator, n_sims, max_considered=max_considered, c_visit=c_visit, c_scale=c_scale,
                       gumbel_scale=gumbel_scale, rng=rng)
    actions, policy = [], []
    for tree, noise in zip(trees, g):
        logits = np.log(np.maximum(tree.P, _EPS))
        score = _root_score(tree, noise, logits, c_visit, c_scale)
        actions.append(_best(score, tree.legal & (tree.N == tree.N[tree.legal].max())))
        sq = scaled_completed_q(tree.v, tree.P, _q(tree), tree.N, tree.legal, c_visit, c_scale)
        policy.append(improved_policy(tree.P, sq, tree.legal))
    return np.array(actions, dtype=np.int64), np.array(policy)
