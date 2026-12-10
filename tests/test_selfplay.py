import os
import random
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import torch

from c4zero import mcts, net, selfplay
from c4zero.game import WIDTH, Position

# A full board with no four in a row; the last move (column 6) draws the game.
DRAWN_GAME = "111111222222533333344444455555666667777776"
LONG_GAME_ARGS = dict(n_sims=7, dirichlet_alpha=None)


def play(starts=None, n_games=1, n_sims=40, seed=0, evaluator=mcts.uniform_evaluator, **kwargs):
    return selfplay.play_games(evaluator, n_games, n_sims, np.random.default_rng(seed), starts=starts, **kwargs)


def random_positions(n: int, seed: int = 0) -> list[Position]:
    rng, out = random.Random(seed), []
    while len(out) < n:
        pos = Position()
        for _ in range(rng.randint(0, 30)):
            pos = pos.play(rng.choice(pos.legal_moves()))
            if pos.is_terminal():
                break
        if not pos.is_terminal():
            out.append(pos)
    return out


def test_a_one_move_win_is_worth_plus_one_to_the_mover():
    data = play(starts=["121212"], n_sims=50, temperature_plies=0)
    assert data.moves == ["1212121"] and data.value.tolist() == [1.0]


def test_a_forced_loss_is_minus_one_for_the_loser_and_plus_one_for_the_winner():
    # after 44556 the second player faces two open threats and cannot stop both
    data = play(starts=["44556"], n_sims=100, temperature_plies=0)
    assert len(data.moves[0]) == 7 and data.value.tolist() == [-1.0, 1.0]


def test_a_drawn_game_is_worth_zero_to_everyone():
    data = play(starts=[DRAWN_GAME[:-1]], temperature_plies=0)
    assert data.moves == [DRAWN_GAME] and data.value.tolist() == [0.0]


def test_policy_targets_are_visit_shares_that_sum_to_one_and_skip_full_columns():
    data = play(starts=["1111112"], n_sims=30, dirichlet_alpha=None)
    assert data.policy.shape[1] == WIDTH
    np.testing.assert_allclose(data.policy.sum(axis=1), 1.0, rtol=1e-6)
    assert (data.policy[:, 0] == 0).all()


def test_root_noise_changes_the_policy_target_and_only_when_asked():
    plain = play(n_sims=70, dirichlet_alpha=None).policy[0]
    noisy = play(n_sims=70, dirichlet_alpha=1.0).policy[0]
    np.testing.assert_allclose(plain, 1 / WIDTH)
    assert not np.allclose(noisy, 1 / WIDTH)


def test_samples_are_the_positions_the_game_passed_through_in_play_order():
    data = play(n_games=2, **LONG_GAME_ARGS)
    first = data.moves[0]
    assert data.planes.dtype == np.float32 and data.planes.shape[1:] == (2, 6, 7)
    for k in (0, 1, len(first) - 1):
        np.testing.assert_array_equal(data.planes[k], Position.from_moves(first[:k]).to_planes())
    assert len(data.planes) == len(data.policy) == len(data.value) == sum(len(m) for m in data.moves)


def test_every_game_ends_in_a_win_or_a_full_board():
    data = play(n_games=6, **LONG_GAME_ARGS)
    for moves in data.moves:
        end = Position.from_moves(moves)
        assert end.last_player_won() or end.is_draw()


def test_mirror_matches_the_games_mirror_and_reverses_the_policy():
    positions = random_positions(6, seed=1)
    planes = np.stack([p.to_planes() for p in positions])
    policy = np.random.default_rng(0).random((6, WIDTH)).astype(np.float32)
    m_planes, m_policy = selfplay.mirror(planes, policy)
    np.testing.assert_array_equal(m_planes, np.stack([p.mirror().to_planes() for p in positions]))
    np.testing.assert_array_equal(m_policy, policy[:, ::-1])
    back = selfplay.mirror(m_planes, m_policy)
    np.testing.assert_array_equal(back[0], planes)
    np.testing.assert_array_equal(back[1], policy)


def test_one_search_per_move_step_over_the_unfinished_games_only(monkeypatch):
    roots_per_call = []

    def spy(roots, *args, **kwargs):
        assert not any(r.is_terminal() for r in roots)
        roots_per_call.append(len(roots))
        return mcts.run_mcts(roots, *args, **kwargs)

    monkeypatch.setattr(selfplay, "run_mcts", spy)
    play(starts=["121212", "121212", ""], n_sims=10, dirichlet_alpha=None)
    assert roots_per_call[:3] == [3, 1, 1]  # the two one-move games are gone after the first step


def test_leaf_batches_never_exceed_the_number_of_games():
    sizes = []

    def spy(positions):
        sizes.append(len(positions))
        return mcts.uniform_evaluator(positions)

    play(n_games=5, n_sims=8, evaluator=spy, dirichlet_alpha=None)
    assert sizes[0] == 5 and max(sizes) == 5


def test_moves_are_sampled_below_the_temperature_cutoff_and_most_visited_above_it():
    def moves(cutoff):
        return play(n_games=60, temperature_plies=cutoff, **LONG_GAME_ARGS).moves

    firsts = {m[0] for m in moves(1)}
    assert len(firsts) >= 4                                   # ply 0 is sampled
    assert {m[1] for m in moves(1)} == {"4"}                  # ply 1 is the centre-first most-visited move
    assert len({m[1] for m in moves(2)}) >= 4                 # a cutoff of 2 samples ply 1 as well
    assert {m[0] for m in moves(0)} == {"4"}


def forced_net(column: int) -> net.PolicyValueNet:
    """A net whose policy puts nearly everything on one column, whatever the board."""
    model = net.PolicyValueNet(filters=4, blocks=1)
    with torch.no_grad():
        model.policy_head[-1].weight.zero_()
        model.policy_head[-1].bias.zero_()
        model.policy_head[-1].bias[column] = 20.0
    return model


@pytest.fixture(scope="module", params=[1, 2], ids=["in-process", "two-workers"])
def pool(request):
    with selfplay.SelfPlayPool(request.param) as p:
        yield p


def test_pool_plays_every_game_and_merges_the_examples(pool):
    data = pool.play(net.PolicyValueNet(filters=4, blocks=1), n_games=5, n_sims=4, seed=0)
    assert len(data.moves) == 5
    assert len(data.planes) == len(data.policy) == len(data.value) == sum(len(m) for m in data.moves)


def test_pool_plays_with_the_weights_it_is_sent_each_time(pool):
    for column in (0, 6):  # the same pool, new weights: nothing may be cached from the last call
        data = pool.play(forced_net(column), n_games=2, n_sims=1, seed=0, temperature_plies=0, dirichlet_alpha=None)
        assert {m[0] for m in data.moves} == {str(column + 1)}


def test_pool_games_differ_between_workers_and_repeat_with_the_same_seed(pool):
    model = net.PolicyValueNet(filters=4, blocks=1)
    first = pool.play(model, n_games=2, n_sims=4, seed=7).moves
    assert first[0] != first[1]
    assert pool.play(model, n_games=2, n_sims=4, seed=7).moves == first
    assert pool.play(model, n_games=2, n_sims=4, seed=8).moves != first


def test_pool_passes_the_search_options_to_every_worker(pool):
    flat = forced_net(0)
    with torch.no_grad():
        flat.policy_head[-1].bias.zero_()
        flat.value_head[-1].weight.zero_()
        flat.value_head[-1].bias.zero_()
    data = pool.play(flat, n_games=2, n_sims=70, seed=0, dirichlet_alpha=None)
    first_of_each_game = data.policy[[0, len(data.moves[0])]]
    np.testing.assert_allclose(first_of_each_game, 1 / WIDTH)


class ExitOnArrival:
    """Kills the process that unpickles it, as a low-memory kill would."""

    def __reduce__(self):
        return (os._exit, (1,))


def test_a_dead_worker_fails_the_call_instead_of_hanging():
    pool = selfplay.SelfPlayPool(2)
    outcome = []

    def call():
        try:
            pool.play(net.PolicyValueNet(filters=4, blocks=1), n_games=2, n_sims=2, seed=0, c_puct=ExitOnArrival())
        except Exception as error:  # noqa: BLE001
            outcome.append(error)

    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    thread.join(60)
    assert not thread.is_alive(), "play hung after a worker died"
    assert outcome and "process" in str(outcome[0]).lower()
    pool.close()


PARENT = """
import os, time
from c4zero import net, selfplay

if __name__ == "__main__":
    pool = selfplay.SelfPlayPool(2)
    pool.play(net.PolicyValueNet(filters=4, blocks=1), n_games=2, n_sims=2, seed=0)
    print(os.getpid(), *pool._pool._processes, flush=True)
    time.sleep(120)
"""


def running(pid: int) -> bool:
    if os.name == "nt":  # os.kill(pid, 0) on Windows would signal the process, not test it
        listing = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True)
        return str(pid) in listing.stdout.split()
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_workers_exit_when_the_main_process_is_killed(tmp_path):
    script = tmp_path / "parent.py"
    script.write_text(PARENT, encoding="utf-8")
    process = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True)
    parent, *workers = map(int, process.stdout.readline().split())
    try:
        assert len(workers) == 2 and all(running(w) for w in workers)
        os.kill(parent, signal.SIGTERM)  # only the parent, as a low-memory kill would
        deadline = time.monotonic() + 30
        while any(running(w) for w in workers) and time.monotonic() < deadline:
            time.sleep(0.5)
        assert not any(running(w) for w in workers), "workers outlived their parent"
    finally:
        process.kill()
        for pid in workers:
            if running(pid):
                os.kill(pid, signal.SIGTERM)


def same_data(a, b):
    np.testing.assert_array_equal(a.planes, b.planes)
    np.testing.assert_array_equal(a.policy, b.policy)
    np.testing.assert_array_equal(a.value, b.value)
    assert a.moves == b.moves


def test_puct_named_explicitly_is_the_default_search():
    same_data(play(n_games=3, **LONG_GAME_ARGS), play(n_games=3, search="puct", **LONG_GAME_ARGS))


def test_gumbel_games_have_consistent_shapes_and_legal_endings():
    data = play(n_games=6, n_sims=7, search="gumbel")
    assert len(data.planes) == len(data.policy) == len(data.value) == sum(len(m) for m in data.moves)
    assert data.planes.shape[1:] == (2, 6, 7) and data.policy.shape[1] == WIDTH
    for moves in data.moves:
        end = Position.from_moves(moves)  # raises on an illegal move
        assert end.last_player_won() or end.is_draw()


def test_gumbel_policy_rows_sum_to_one_and_skip_full_columns():
    data = play(starts=["1111112"], n_sims=30, search="gumbel")
    np.testing.assert_allclose(data.policy.sum(axis=1), 1.0, rtol=1e-6)
    assert (data.policy[:, 0] == 0).all()


def test_gumbel_search_plays_the_immediate_win_and_labels_it_plus_one():
    data = play(starts=["121212"], n_sims=8, search="gumbel", gumbel={"gumbel_scale": 0.0})
    assert data.moves == ["1212121"] and data.value.tolist() == [1.0]


def test_gumbel_search_ignores_temperature_and_root_noise():
    base = play(n_games=3, n_sims=8, search="gumbel", temperature_plies=0, dirichlet_alpha=None)
    same_data(base, play(n_games=3, n_sims=8, search="gumbel", temperature_plies=10, dirichlet_alpha=1.0))


def test_an_unknown_search_is_refused_before_any_work():
    with pytest.raises(ValueError, match="search"):
        play(search="alphabeta")


def test_pool_plays_gumbel_games_with_the_options_it_is_given(pool):
    data = pool.play(net.PolicyValueNet(filters=4, blocks=1), n_games=3, n_sims=4, seed=0,
                     search="gumbel", gumbel={"max_considered": 4})
    assert len(data.moves) == 3
    assert len(data.planes) == len(data.policy) == len(data.value) == sum(len(m) for m in data.moves)
    np.testing.assert_allclose(data.policy.sum(axis=1), 1.0, rtol=1e-6)


def test_gumbel_options_reach_run_gumbel(monkeypatch):
    seen = []
    real = selfplay.run_gumbel
    monkeypatch.setattr(selfplay, "run_gumbel", lambda *a, **kw: (seen.append(kw), real(*a, **kw))[1])
    play(starts=["121212"], n_sims=8, search="gumbel", gumbel={"gumbel_scale": 0.0, "max_considered": 3})
    assert seen and all(kw["gumbel_scale"] == 0.0 and kw["max_considered"] == 3 for kw in seen)
