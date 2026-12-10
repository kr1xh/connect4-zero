import numpy as np
import pytest

from c4zero import gumbel
from c4zero.game import WIDTH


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
