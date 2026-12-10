import random

import numpy as np
import pytest

from c4zero import gumbel
from c4zero.game import WIDTH, Position
from c4zero.mcts import uniform_evaluator


def arr(*head):
    out = np.zeros(WIDTH)
    out[:len(head)] = head
    return out


def case():
    """The worked example from the design: three legal columns, two visited."""
    prior = arr(.5, .3, .2)
    q = arr(.4, -.2, 0)
    visits = np.array([2, 1, 0, 0, 0, 0, 0])
    legal = np.array([True, True, True, False, False, False, False])
    return 0.2, prior, q, visits, legal


@pytest.mark.parametrize("m, n, expected", [
    (4, 8, (0, 0, 0, 0, 1, 1, 2, 2)),
    (2, 2, (0, 0)),
    (7, 16, (0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4)),
    (3, 6, (0, 0, 0, 1, 1, 2)),
    (2, 5, (0, 0, 1, 1, 2)),
    (4, 3, (0, 0, 0)),
    (1, 3, (0, 1, 2)),
])
def test_visit_schedule_values(m, n, expected):
    assert gumbel.visit_schedule(m, n) == expected


def test_visit_schedule_length_and_monotone():
    for m in range(1, 8):
        for n in range(1, 41):
            seq = gumbel.visit_schedule(m, n)
            assert len(seq) == n
            assert all(a <= b for a, b in zip(seq, seq[1:]))


def test_mixed_value_worked_example():
    assert gumbel.mixed_value(*case()) == pytest.approx(0.18125)


def test_mixed_value_nothing_visited_returns_v_raw():
    _, prior, q, _, legal = case()
    assert gumbel.mixed_value(0.37, prior, q, np.zeros(WIDTH, dtype=int), legal) == 0.37


def test_scaled_completed_q_worked_example():
    out = gumbel.scaled_completed_q(*case())
    assert out == pytest.approx([5.2, 0.0, 3.3041666667, 0, 0, 0, 0])


def test_scaled_completed_q_all_equal_is_zero():
    v_raw, prior, _, _, legal = case()
    out = gumbel.scaled_completed_q(v_raw, prior, np.zeros(WIDTH), np.zeros(WIDTH, dtype=int), legal)
    assert np.all(out == 0)


def test_scaled_completed_q_scale_grows_with_visits_and_c_scale():
    v_raw, prior, q, visits, legal = case()
    base = gumbel.scaled_completed_q(v_raw, prior, q, visits, legal)
    more = visits.copy()
    more[0] = 12
    # multiplier is (50 + visits.max()) * 0.1
    assert gumbel.scaled_completed_q(v_raw, prior, q, more, legal).max() == pytest.approx(6.2)
    assert gumbel.scaled_completed_q(v_raw, prior, q, visits, legal, c_scale=0.2) == pytest.approx(2 * base)


def test_improved_policy_basic_properties():
    legal = np.array([True, True, True, True, False, False, False])
    pi = gumbel.improved_policy(arr(.4, .3, .2, .1), arr(0, 1.0, 0, 0), legal)
    assert pi.sum() == pytest.approx(1)
    assert np.all(pi[~legal] == 0)
    logits = np.log([.4, .3, .2, .1]) + np.array([0, 1.0, 0, 0])
    expected = np.exp(logits) / np.exp(logits).sum()
    assert pi[:4] == pytest.approx(expected)
    # higher scaled_q raises the probability
    flat = gumbel.improved_policy(arr(.4, .3, .2, .1), np.zeros(WIDTH), legal)
    assert pi[1] > flat[1]


def test_improved_policy_equal_inputs_equal_probabilities():
    legal = np.array([True] * 5 + [False] * 2)
    pi = gumbel.improved_policy(arr(.2, .2, .2, .2, .2), np.zeros(WIDTH), legal)
    assert pi[:5] == pytest.approx([.2] * 5)


def test_improved_policy_large_scaled_q_is_stable():
    legal = np.array([True, True] + [False] * 5)
    pi = gumbel.improved_policy(arr(.5, .5), arr(1e4, 0), legal)
    assert np.isfinite(pi).all()
    assert pi[0] == pytest.approx(1)


def test_helpers_ignore_illegal_columns():
    v_raw, prior, q, visits, legal = case()
    prior2, q2, visits2 = prior.copy(), q.copy(), visits.copy()
    prior2[5], q2[5], visits2[5] = 0.9, 50.0, 40
    q2[6], visits2[6] = -50.0, 7
    assert gumbel.mixed_value(v_raw, prior2, q2, visits2, legal) == pytest.approx(
        gumbel.mixed_value(v_raw, prior, q, visits, legal))
    sq = gumbel.scaled_completed_q(v_raw, prior, q, visits, legal)
    sq2 = gumbel.scaled_completed_q(v_raw, prior2, q2, visits2, legal)
    assert sq2 == pytest.approx(sq)
    assert np.all(sq2[~legal] == 0)
    assert gumbel.improved_policy(prior2, sq2, legal) == pytest.approx(gumbel.improved_policy(prior, sq, legal))
    assert (gumbel.interior_action(prior2, v_raw, q2, visits2, legal)
            == gumbel.interior_action(prior, v_raw, q, visits, legal))


def test_interior_action_worked_examples():
    prior = arr(.6, .3, .1)
    legal = np.array([True, True, True] + [False] * 4)
    zero_q = np.zeros(WIDTH)
    assert gumbel.interior_action(prior, 0.0, zero_q, np.zeros(WIDTH, dtype=int), legal) == 0
    assert gumbel.interior_action(prior, 0.0, zero_q, np.array([3, 0, 0, 0, 0, 0, 0]), legal) == 1


def test_interior_action_never_illegal():
    legal = np.array([True, True, False, False, False, True, False])
    prior = arr(.05, .05, 0, 0, 0, 0.0, .9)   # all the mass on illegal column 6
    q = arr(0, 0, 0, 0, 0, 0, 5.0)
    for visits in (np.zeros(WIDTH, dtype=int), np.array([9, 9, 0, 0, 0, 9, 0])):
        assert legal[gumbel.interior_action(prior, 0.0, q, visits, legal)]


def test_interior_action_tie_goes_to_center():
    legal = np.ones(WIDTH, dtype=bool)
    no_visits = np.zeros(WIDTH, dtype=int)
    assert gumbel.interior_action(np.full(WIDTH, 1 / WIDTH), 0.0, np.zeros(WIDTH), no_visits, legal) == 3
    legal[3] = False
    prior = np.where(legal, 1 / 6, 0.0)
    assert gumbel.interior_action(prior, 0.0, np.zeros(WIDTH), no_visits, legal) == 2


def fixed_priors_evaluator(priors, root_value=0.0):
    """Same priors everywhere; the value is root_value on the empty board and 0 elsewhere."""
    def evaluate(positions):
        values = np.array([root_value if p.moves == 0 else 0.0 for p in positions])
        return np.tile(np.asarray(priors, dtype=float), (len(positions), 1)), values
    return evaluate


def hashed_evaluator(positions):
    """Distinct but reproducible priors and values per position."""
    priors = np.array([np.random.default_rng(p.key() % 2**32).random(WIDTH) + 0.05 for p in positions])
    values = np.array([np.random.default_rng(p.key() % 2**32 + 1).uniform(-1, 1) for p in positions])
    return priors, values


def spy_evaluator(batches, seen):
    def evaluate(positions):
        batches.append(len(positions))
        seen.extend(positions)
        return uniform_evaluator(positions)
    return evaluate


def run(roots, evaluator, n_sims, seed=0, **kw):
    return gumbel.run_gumbel(roots, evaluator, n_sims, rng=np.random.default_rng(seed), **kw)


def search(roots, evaluator, n_sims, seed=0, **kw):
    return gumbel._search(roots, evaluator, n_sims, rng=np.random.default_rng(seed), **kw)


def one_move_left(ply=41):
    for seed in range(1000):
        r, pos = random.Random(seed), Position()
        while pos.moves < ply and not pos.is_terminal():
            pos = pos.play(r.choice(pos.legal_moves()))
        if pos.moves == ply and not pos.is_terminal():
            return pos
    raise AssertionError("no position found")


FULL_COLUMN = Position.from_moves("111111")


def test_run_gumbel_shapes_and_full_column():
    assert not FULL_COLUMN.can_play(0) and not FULL_COLUMN.is_terminal()
    roots = [Position(), FULL_COLUMN, Position.from_moves("4453")]
    actions, policy = run(roots, hashed_evaluator, 20)
    assert actions.shape == (3,) and actions.dtype == np.int64
    assert policy.shape == (3, WIDTH) and policy.dtype == np.float64
    assert policy.sum(axis=1) == pytest.approx(1)
    assert all(root.can_play(int(a)) for root, a in zip(roots, actions))
    assert policy[1, 0] == 0
    for seed in range(40):
        actions, policy = run([FULL_COLUMN] * 10, hashed_evaluator, 7, seed=seed)
        assert (actions != 0).all() and (policy[:, 0] == 0).all()


def test_run_gumbel_errors():
    with pytest.raises(ValueError, match="raw policy"):
        run([Position()], uniform_evaluator, 0)
    won = Position.from_moves("1212121")
    assert won.is_terminal()
    with pytest.raises(ValueError, match="not finished"):
        run([Position(), won], uniform_evaluator, 4)


def test_budget_and_schedule():
    (node,), _ = search([Position()], uniform_evaluator, 8, gumbel_scale=0)
    assert node.N.sum() == 8
    assert node.N.tolist() == [1, 1, 1, 2, 1, 1, 1]
    (node,), _ = search([Position()], uniform_evaluator, 2, gumbel_scale=0)
    assert node.N.tolist() == [0, 0, 1, 1, 0, 0, 0]
    actions, _ = run([Position()], uniform_evaluator, 2, gumbel_scale=0)
    assert actions[0] == 3


def test_one_simulation_samples_the_prior():
    priors = [0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.015625]
    actions, _ = run([Position()] * 2000, fixed_priors_evaluator(priors), 1, seed=7)
    freq = np.bincount(actions, minlength=WIDTH) / 2000
    assert freq == pytest.approx(priors, abs=0.04)


def test_noise_off_and_seeding():
    roots = [Position(), Position.from_moves("4453"), Position.from_moves("112233")]
    a0, p0 = run(roots, hashed_evaluator, 30, seed=0, gumbel_scale=0)
    a1, p1 = run(roots, hashed_evaluator, 30, seed=1, gumbel_scale=0)
    assert (a0 == a1).all() and p0 == pytest.approx(p1)
    a2, p2 = run(roots, hashed_evaluator, 30, seed=5)
    a3, p3 = run(roots, hashed_evaluator, 30, seed=5)
    assert (a2 == a3).all() and (p2 == p3).all()


def test_forced_win():
    actions, policy = run([Position.from_moves("121212")], uniform_evaluator, 8, gumbel_scale=0)
    assert actions[0] == 0
    assert policy[0].argmax() == 0 and policy[0, 0] > 0.5


def test_forced_block():
    pos = Position.from_moves("12121")
    actions, policy = run([pos], uniform_evaluator, 200, gumbel_scale=0)
    assert actions[0] == 0
    assert policy[0].argmax() == 0


def test_batching_and_terminals_skipped():
    batches, seen = [], []
    run([Position()] * 3, spy_evaluator(batches, seen), 5)
    assert batches == [3] * 6
    batches, seen = [], []
    run([one_move_left(), Position()], spy_evaluator(batches, seen), 4)
    assert batches[0] == 2 and batches[1:] == [1, 1, 1, 1]
    batches, seen = [], []
    run([Position.from_moves("121212"), one_move_left(), Position()], spy_evaluator(batches, seen), 16)
    assert not any(p.is_terminal() for p in seen)


def test_deep_search_finishes_with_the_expected_visit_total():  # a crash and termination check, not a masking proof
    (node,), _ = search([FULL_COLUMN], hashed_evaluator, 64)
    assert node.N.sum() == 64 and node.N[0] == 0
    # column 1 holds five stones: it fills up one ply down and must never be entered again
    (node,), _ = search([Position.from_moves("11111")], hashed_evaluator, 200)
    assert node.N.sum() == 200


def test_raw_network_value_shapes_the_policy():
    pos = [Position()]
    _, up = run(pos, fixed_priors_evaluator(np.full(WIDTH, 1 / WIDTH), 0.9), 3, gumbel_scale=0)
    _, down = run(pos, fixed_priors_evaluator(np.full(WIDTH, 1 / WIDTH), -0.9), 3, gumbel_scale=0)
    assert not np.allclose(up, down)
    assert up[0, [2, 3, 4]].sum() < down[0, [2, 3, 4]].sum()   # a good root value favours the unvisited columns


def valued_evaluator(priors, root_value, child_value):
    """Fixed priors everywhere; the value is root_value at the root and child_value(pos) below it."""
    def evaluate(positions):
        values = [root_value if pos.moves == 0 else child_value(pos) for pos in positions]
        return np.tile(priors, (len(positions), 1)), np.array(values)
    return evaluate


def test_the_final_action_is_picked_among_the_most_visited_columns():
    # columns 0 and 1 are searched and look bad; an unsearched column's mixed value looks better, but it was not visited
    priors = arr(.5, .4, .02, .02, .02, .02, .02)
    evaluator = valued_evaluator(priors, root_value=0.9, child_value=lambda pos: 1.0)
    actions, policy = gumbel.run_gumbel([Position()], evaluator, 2, gumbel_scale=0.0, rng=np.random.default_rng(0))
    assert actions[0] in (0, 1)
    assert policy[0, 2] > policy[0, 0]  # the improved policy does lean to the unsearched columns


def test_the_child_value_decides_between_equally_visited_columns():
    # column 0 has the higher prior but its child is good for the opponent; column 1 is good for us
    first, second = Position().play(0).key(), Position().play(1).key()
    child = lambda pos: 0.8 if pos.key() == first else -0.8 if pos.key() == second else 0.0
    evaluator = valued_evaluator(arr(.6, .4), root_value=0.0, child_value=child)
    actions, policy = gumbel.run_gumbel([Position()], evaluator, 2, gumbel_scale=0.0, rng=np.random.default_rng(0))
    assert actions[0] == 1
    assert policy[0, 1] > policy[0, 0]


def test_inner_nodes_get_their_own_network_value(monkeypatch):
    seen = []
    real = gumbel.interior_action
    monkeypatch.setattr(gumbel, "interior_action",
                        lambda prior, v_raw, *rest, **kw: (seen.append(v_raw), real(prior, v_raw, *rest, **kw))[1])
    evaluator = valued_evaluator(arr(.4, .3, .3), root_value=0.9, child_value=lambda pos: 0.37)
    gumbel.run_gumbel([Position()], evaluator, 30, gumbel_scale=0.0, rng=np.random.default_rng(0))
    assert seen and set(seen) == {0.37}
