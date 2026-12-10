"""Gumbel AlphaZero search pieces after Danihelka et al. 2022, checked against DeepMind's mctx.
Pure helpers over per-node arrays of shape (7,): prior, q (side to move's view), visits and a legal mask.
"""
import math

import numpy as np

from c4zero.game import CENTER_ORDER, WIDTH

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
