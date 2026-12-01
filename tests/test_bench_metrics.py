import json
import random

import pytest

from c4zero import bench, mcts, solver
from c4zero.game import Position


def row(moves: str, scores: list[int | None]) -> bench.Row:
    return bench.Row(moves, len(moves), scores, False, False)


def plays(col: int):
    return lambda pos: col


def test_accuracy_exact_vs_value():
    r = row("4444", [3, 1, None, -2, -2, -2, -2])
    assert bench.accuracy(plays(1), [r]) == {"4-9": {"value": 1.0, "exact": 0.0, "n": 1}}
    assert bench.accuracy(plays(0), [r]) == {"4-9": {"value": 1.0, "exact": 1.0, "n": 1}}


def test_accuracy_value_draw_vs_loss():
    r = row("4444", [0, -2, 0, -1, -2, -3, -4])
    assert bench.accuracy(plays(2), [r])["4-9"]["value"] == 1.0
    assert bench.accuracy(plays(1), [r])["4-9"]["value"] == 0.0
    loss = row("4444", [-3, -5, -2, -9, -9, -9, -9])
    assert bench.accuracy(plays(0), [loss])["4-9"] == {"value": 1.0, "exact": 0.0, "n": 1}
    win = row("4444", [1, 0, -1, -1, -1, -1, -1])
    assert bench.accuracy(plays(1), [win])["4-9"]["value"] == 0.0


def test_accuracy_groups_by_band_and_averages():
    rows = [row("4444", [1, -1, -1, -1, -1, -1, -1]),
            row("4444", [-1, 1, -1, -1, -1, -1, -1]),
            row("121212343434", [2, 0, 0, 0, 0, 0, 0])]
    result = bench.accuracy(plays(0), rows)
    assert result == {"4-9": {"value": 0.5, "exact": 0.5, "n": 2},
                      "10-19": {"value": 1.0, "exact": 1.0, "n": 1}}


def test_accuracy_rejects_an_illegal_choice():
    with pytest.raises(ValueError, match="illegal"):
        bench.accuracy(plays(2), [row("4444", [1, 0, None, 0, 0, 0, 0])])


def test_random_agent_is_seeded_and_legal():
    pos = Position.from_moves("1111112")
    a, b = bench.random_agent(3), bench.random_agent(3)
    picks = [a(pos) for _ in range(200)]
    assert picks == [b(pos) for _ in range(200)]
    assert 0 not in picks and set(picks) == {1, 2, 3, 4, 5, 6}


def test_mcts_agent_takes_the_win():
    agent = bench.mcts_agent(mcts.uniform_evaluator, 200, seed=0)
    assert agent(Position.from_moves("121212")) == 0


def test_mcts_agent_plays_the_most_visited_not_a_sample():
    # 7 simulations with a flat evaluator visit every column once; a tie goes to the centre whatever the seed.
    assert {bench.mcts_agent(mcts.uniform_evaluator, 7, seed=s)(Position()) for s in range(10)} == {3}


def random_game(seed: int) -> str | None:
    """Moves of a uniformly random game stopped at ply 30-36, or None if it ended first."""
    rng, pos, moves = random.Random(seed), Position(), ""
    target = rng.randint(30, 36)
    while pos.moves < target:
        col = rng.choice(pos.legal_moves())
        pos, moves = pos.play(col), moves + str(col + 1)
        if pos.is_terminal():
            return None
    return moves


def late_rows(want_win: int, want_draw: int) -> list[bench.Row]:
    """Solver-labelled late positions whose worst legal move throws the result away."""
    wins, draws, seed = [], [], 0
    while len(wins) < want_win or len(draws) < want_draw:
        moves, seed = random_game(seed), seed + 1
        if moves is None:
            continue
        r = bench.label(moves)
        legal = [s for s in r.scores if s is not None]
        if max(legal) > 0 and min(legal) <= 0 and len(wins) < want_win:
            wins.append(r)
        elif max(legal) == 0 and min(legal) < 0 and len(draws) < want_draw:
            draws.append(r)
    return wins + draws


def perfect_agent(pos: Position) -> int:
    return solver.best_moves(pos)[0]


def worst_agent(pos: Position) -> int:
    scores = solver.move_scores(pos)
    return min((s, c) for c, s in enumerate(scores) if s is not None)[1]


def test_conversion_perfect_agent_keeps_everything():
    result = bench.conversion(perfect_agent, late_rows(5, 3), max_positions=10, seed=0)
    assert result == {"win_kept": 1.0, "draw_kept": 1.0, "n_win": 5, "n_draw": 3}


def test_conversion_worst_agent_keeps_nothing():
    result = bench.conversion(worst_agent, late_rows(5, 3), max_positions=10, seed=0)
    assert result == {"win_kept": 0.0, "draw_kept": 0.0, "n_win": 5, "n_draw": 3}


def test_conversion_samples_at_most_max_positions():
    result = bench.conversion(perfect_agent, late_rows(5, 3), max_positions=2, seed=0)
    assert (result["n_win"], result["n_draw"]) == (2, 2)


def test_eval_cli_writes_json(tmp_path):
    path = tmp_path / "positions.tsv"
    bench.append_rows(path, [row("4444", [3, 1, 0, -2, -2, -2, -2]), row("4444", [-1, -1, -1, 2, -1, -1, -1])])
    out = tmp_path / "out" / "heuristic.json"
    bench.main(["eval", "--agent", "heuristic", "--bench", str(path), "--conversion", "0", "--out", str(out)])
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["agent"] == "heuristic"
    assert result["accuracy"]["4-9"] == {"value": 0.5, "exact": 0.5, "n": 2}
    assert result["conversion"] is None


def test_eval_conversion_ignores_limit(tmp_path):
    # Every agent plays out the same positions, however many accuracy rows it was limited to.
    path = tmp_path / "positions.tsv"
    bench.append_rows(path, late_rows(3, 0))
    out = tmp_path / "heuristic.json"
    bench.main(["eval", "--agent", "heuristic", "--bench", str(path), "--limit", "1", "--conversion", "10", "--out", str(out)])
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["accuracy"]["30+"]["n"] == 1
    assert result["conversion"]["n_win"] == 3


def test_eval_limit_takes_first_rows_of_each_band(tmp_path):
    path = tmp_path / "positions.tsv"
    early = [row("4444", [0, 0, 0, 1, 0, 0, 0]), row("4444", [0, 1, 0, 0, 0, 0, 0])]
    middle = [row("121212343434", [0, 1, 0, 0, 0, 0, 0]), row("121212343434", [1, 0, 0, 0, 0, 0, 0])]
    bench.append_rows(path, early + middle)
    out = tmp_path / "heuristic.json"
    bench.main(["eval", "--agent", "heuristic", "--bench", str(path), "--limit", "1", "--conversion", "0", "--out", str(out)])
    result = json.loads(out.read_text(encoding="utf-8"))["accuracy"]
    assert result == {"4-9": {"value": 1.0, "exact": 1.0, "n": 1}, "10-19": {"value": 0.0, "exact": 0.0, "n": 1}}
