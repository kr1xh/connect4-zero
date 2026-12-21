import random

import numpy as np
import pytest

from c4zero import mcts
from c4zero.game import Position


def evaluator_with_values(values_by_key: dict[int, float]):
    """Uniform priors; the value is looked up by position key, 0 otherwise."""
    def evaluate(positions):
        priors = np.full((len(positions), 7), 1 / 7)
        values = np.array([values_by_key.get(p.key(), 0.0) for p in positions])
        return priors, values
    return evaluate


def strict_evaluator(calls: list[int]):
    def evaluate(positions):
        calls.append(len(positions))
        for p in positions:
            if p.is_terminal():
                raise AssertionError(f"terminal position sent to the evaluator:\n{p}")
        return mcts.uniform_evaluator(positions)
    return evaluate


def near_full_positions(n: int, ply: int) -> list[Position]:
    found, seed = [], 0
    while len(found) < n:
        rng, pos = random.Random(seed), Position()
        while pos.moves < ply and not pos.is_terminal():
            pos = pos.play(rng.choice(pos.legal_moves()))
        if pos.moves == ply and not pos.is_terminal():
            found.append(pos)
        seed += 1
    return found


def test_visits_sum_to_sims():
    roots = [Position(), Position.from_moves("1111112")]   # column 1 is full in the second
    visits = mcts.run_mcts(roots, mcts.uniform_evaluator, 50)
    assert visits.shape == (2, 7) and visits.dtype.kind == "i"
    assert (visits.sum(axis=1) == 50).all()
    assert visits[1, 0] == 0


def test_finds_immediate_win():
    visits = mcts.run_mcts([Position.from_moves("121212")], mcts.uniform_evaluator, 200)
    assert visits[0].argmax() == 0


def test_blocks_immediate_loss():
    visits = mcts.run_mcts([Position.from_moves("12121")], mcts.uniform_evaluator, 400)
    assert visits[0].argmax() == 0


def test_terminal_leaf_not_evaluated():
    calls: list[int] = []
    visits = mcts.run_mcts([Position.from_moves("121212"), Position.from_moves("12121")],
                           strict_evaluator(calls), 200)
    assert visits[0].argmax() == 0 and calls


def test_rejects_finished_root():
    with pytest.raises(ValueError):
        mcts.run_mcts([Position.from_moves("1212121")], mcts.uniform_evaluator, 10)


def test_sign_convention():
    # A value is for the side to move in the evaluated position, so -1 there is good for the root player.
    root = Position()
    child = root.play(2).key()
    good = mcts.run_mcts([root], evaluator_with_values({child: -1.0}), 100)[0]
    assert good.argmax() == 2
    bad = mcts.run_mcts([root], evaluator_with_values({child: 1.0}), 100)[0]
    assert bad[2] == bad.min()


def test_batches_across_roots():
    calls: list[int] = []
    roots = [Position(), Position.from_moves("44"), Position.from_moves("4453")]
    mcts.run_mcts(roots, strict_evaluator(calls), 30)
    assert max(calls) <= len(roots) and max(calls) == len(roots)


def test_illegal_priors_are_masked():
    def favours_full_column(positions):
        priors = np.zeros((len(positions), 7))
        priors[:, 0] = 1.0                       # all prior mass on column 1, which is full at the root
        return priors, np.zeros(len(positions))
    visits = mcts.run_mcts([Position.from_moves("1111112")], favours_full_column, 40)
    assert visits[0, 0] == 0 and visits[0].sum() == 40
    assert (visits[0, 1:] > 0).all()             # the masked mass is spread over the legal columns


def test_full_column_never_chosen_when_every_move_looks_lost():
    def every_reply_wins(positions):               # +1 for the side to move: each root child looks lost
        return np.full((len(positions), 7), 1 / 7), np.ones(len(positions))
    visits = mcts.run_mcts([Position.from_moves("1111112")], every_reply_wins, 50)
    assert visits[0, 0] == 0 and visits[0].sum() == 50


def test_first_visit_follows_the_prior():
    def favours_column_6(positions):
        priors = np.full((len(positions), 7), 0.01)
        priors[:, 5] = 0.94
        return priors, np.zeros(len(positions))
    assert mcts.run_mcts([Position()], favours_column_6, 1)[0].argmax() == 5


def test_select_move_temperature_zero_argmax_ties_center():
    rng = np.random.default_rng(0)
    assert mcts.select_move(np.array([5, 0, 0, 1, 0, 0, 5]), 0.0, rng) == 0
    assert mcts.select_move(np.array([5, 0, 5, 1, 5, 0, 5]), 0.0, rng) == 2
    assert mcts.select_move(np.array([0, 0, 0, 9, 0, 0, 0]), 0.0, rng) == 3


def test_select_move_samples_in_proportion():
    rng = np.random.default_rng(1)
    picks = [mcts.select_move(np.array([0, 0, 30, 10, 0, 0, 0]), 1.0, rng) for _ in range(2000)]
    assert set(picks) == {2, 3}
    assert 0.7 < picks.count(2) / len(picks) < 0.8


def test_select_move_low_temperature_does_not_overflow():
    rng = np.random.default_rng(2)
    visits = np.array([0, 0, 1000, 900, 1, 0, 0])    # 1000 ** 1000 overflows; (0.9) ** 1000 is about 1e-46
    assert {mcts.select_move(visits, 0.001, rng) for _ in range(50)} == {2}


def test_dirichlet_changes_only_with_alpha():
    roots = [Position.from_moves("44")]
    plain = [mcts.run_mcts(roots, mcts.uniform_evaluator, 60, rng=np.random.default_rng(s)) for s in (0, 1)]
    assert (plain[0] == plain[1]).all()
    noisy = [mcts.run_mcts(roots, mcts.uniform_evaluator, 60, dirichlet_alpha=0.3,
                           rng=np.random.default_rng(s)) for s in (0, 1)]
    assert (noisy[0] != noisy[1]).any()


def test_rollout_evaluator_uniform_priors_and_exact_last_move():
    positions = near_full_positions(20, 41)      # one empty cell: the playout is forced
    priors, values = mcts.RolloutEvaluator(seed=0)(positions)
    assert priors.shape == (20, 7) and np.allclose(priors, 1 / 7)
    for pos, v in zip(positions, values):
        col = pos.legal_moves()[0]
        assert v == (1.0 if pos.is_winning_move(col) else 0.0)


def test_rollout_evaluator_is_seeded():
    positions = [Position.from_moves("4453"), Position(), Position.from_moves("12")]
    _, a = mcts.RolloutEvaluator(seed=5)(positions * 10)
    _, b = mcts.RolloutEvaluator(seed=5)(positions * 10)
    assert (a == b).all() and set(a) <= {-1.0, 0.0, 1.0} and len(set(a)) > 1


def test_zero_simulations_are_refused():
    with pytest.raises(ValueError, match="at least one simulation"):
        mcts.run_mcts([Position()], mcts.uniform_evaluator, 0)
