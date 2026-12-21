import random
from functools import lru_cache
from pathlib import Path

import pytest

from c4zero import solver
from c4zero.game import Position

PONS = Path(__file__).resolve().parent.parent / "data" / "pons"


def pons_lines(name: str, n: int) -> list[tuple[str, int]]:
    path = PONS / f"Test_{name}"
    if not path.exists():
        pytest.skip(f"{path} is missing; run python scripts/get_pons_sets.py --only {name}")
    lines = path.read_text().splitlines()
    assert len(lines) == 1000, f"{path} has {len(lines)} lines, a Pons set has 1000"
    rows = []
    for line in lines[:n]:
        moves, score = line.split()
        rows.append((moves, int(score)))
    return rows


def win_now_score(pos: Position) -> int:
    return (43 - pos.moves) // 2


@lru_cache(maxsize=None)
def slow_score(pos: Position) -> int:
    """Plain negamax over every move, no pruning, memoised on the position."""
    legal = pos.legal_moves()
    if not legal:
        return 0
    if any(pos.is_winning_move(c) for c in legal):
        return win_now_score(pos)
    return max(-slow_score(pos.play(c)) for c in legal)


def late_positions(n: int, min_ply: int) -> list[Position]:
    found, seed = [], 0
    while len(found) < n:
        rng, pos = random.Random(seed), Position.from_moves("")
        target = rng.randint(min_ply, 38)
        while pos.moves < target and not pos.is_terminal():
            pos = pos.play(rng.choice(pos.legal_moves()))
        if pos.moves == target and not pos.is_terminal():
            found.append(pos)
        seed += 1
    return found


def test_missing_library_message(monkeypatch, tmp_path):
    monkeypatch.setattr(solver, "LIB_PATH", tmp_path / "missing.dll")
    monkeypatch.setattr(solver, "_lib", None)
    with pytest.raises(RuntimeError, match="run python -m c4zero.build_solver"):
        solver.solve(Position.from_moves("4"))


def test_solve_rejects_finished_position():
    with pytest.raises(ValueError):
        solver.solve(Position.from_moves("1212121"))
    with pytest.raises(ValueError):
        solver.move_scores(Position.from_moves("1212121"))


def test_immediate_win_score():
    pos = Position.from_moves("121212")
    assert solver.solve(pos) == 22 - 4
    assert solver.move_scores(pos)[0] == 18
    assert solver.best_moves(pos) == [0]


def test_forced_loss_score():
    # First player holds columns 4-6 of the bottom row with both ends open; second player to move cannot block both.
    pos = Position.from_moves("44556")
    reply = pos.play(1)
    assert reply.is_winning_move(2) and reply.is_winning_move(6)
    assert solver.solve(pos) == -((42 - pos.moves) // 2)  # the first player wins with their 4th stone: -18


def test_transposition_table_reuses_work():
    # Middle-game position from Pons' L2_R2 set (score 0); a repeat solve should mostly hit the table.
    pos = Position.from_moves("274552224131661")
    solver.reset()
    assert solver.solve(pos) == 0
    first = solver.nodes()
    assert solver.solve(pos) == 0
    assert solver.nodes() - first < first // 10


def test_move_scores_marks_full_column_none():
    positions = [p for p in late_positions(10, min_ply=34) if not all(p.can_play(c) for c in range(7))]
    assert positions
    for pos in positions:
        scores = solver.move_scores(pos)
        assert [s is None for s in scores] == [not pos.can_play(c) for c in range(7)]
        assert all(isinstance(s, int) for s in scores if s is not None)


def test_matches_python_negamax_late_game():
    solver.reset()
    for pos in late_positions(30, min_ply=34):
        assert solver.solve(pos) == slow_score(pos), str(pos)
        expected = [None if not pos.can_play(c) else win_now_score(pos) if pos.is_winning_move(c)
                    else -slow_score(pos.play(c)) for c in range(7)]
        assert solver.move_scores(pos) == expected, str(pos)
        top = max(s for s in expected if s is not None)
        assert solver.best_moves(pos) == [c for c, s in enumerate(expected) if s == top]


def test_pons_end_easy_sample():
    for moves, score in pons_lines("L3_R1", 200):
        assert solver.solve(Position.from_moves(moves)) == score, moves


@pytest.mark.slow
def test_pons_middle_sample():
    for moves, score in pons_lines("L2_R1", 50):
        assert solver.solve(Position.from_moves(moves)) == score, moves
