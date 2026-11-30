import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from c4zero.game import CENTER_ORDER, HEIGHT, WIDTH, Position
from naive_board import NaiveBoard

# Found once with seeded random play on the naive board (seeds 344 and 1584), then fixed here.
DRAWN_GAME = "441365675334466335442232661515577771217122"
LAST_STONE_WIN = "733651575511722656534266327317322716144444"


def test_constants():
    assert (WIDTH, HEIGHT) == (7, 6)
    assert CENTER_ORDER == (3, 2, 4, 1, 5, 0, 6)


def test_empty_position():
    p = Position.from_moves("")
    assert p.moves == 0
    assert p.legal_moves() == list(range(7))
    assert not p.is_terminal()


def test_vertical_win():
    assert Position.from_moves("1212121").last_player_won()


def test_horizontal_win():
    assert Position.from_moves("1122334").last_player_won()


def test_diagonal_up_win():
    assert Position.from_moves("1223433454").is_winning_move(3)
    assert Position.from_moves("12234334544").last_player_won()


def test_diagonal_down_win():
    assert Position.from_moves("7665455434").is_winning_move(3)
    assert Position.from_moves("76654554344").last_player_won()


def test_three_in_a_row_is_not_a_win():
    p = Position.from_moves("121212")
    assert not p.last_player_won()
    assert p.is_winning_move(0)
    assert not p.is_winning_move(1)


def test_edge_no_wraparound():
    # First player holds columns 5-7 of the bottom row and column 1 of the row above.
    # Read row-major, those four cells are consecutive; on the board they are not connected.
    p = Position.from_moves("516272")
    assert not p.is_winning_move(0)
    assert not p.play(0).last_player_won()


def test_full_board_draw():
    p = Position.from_moves(DRAWN_GAME)
    assert p.moves == 42
    assert p.is_draw() and p.is_terminal()
    assert not p.last_player_won()
    assert p.legal_moves() == []


def test_last_stone_win_is_not_draw():
    p = Position.from_moves(LAST_STONE_WIN)
    assert p.moves == 42
    assert p.last_player_won()
    assert not p.is_draw()
    assert p.is_terminal()


def test_play_full_column_raises():
    p = Position.from_moves("111111")  # column 1 holds six alternating stones, nobody has won
    assert not p.is_terminal()
    assert not p.can_play(0)
    assert 0 not in p.legal_moves()
    with pytest.raises(ValueError):
        p.play(0)


def test_play_after_win_raises():
    p = Position.from_moves("1212121")
    assert p.legal_moves() == []
    with pytest.raises(ValueError):
        p.play(3)


@pytest.mark.parametrize("bad", ["0", "8", "a", "1111111"])
def test_from_moves_rejects_bad_sequences(bad):
    with pytest.raises(ValueError):
        Position.from_moves(bad)


def test_play_is_pure():
    p = Position.from_moves("44")
    q = p.play(3)
    assert p == Position.from_moves("44")
    assert q.moves == 3


def test_same_stones_by_different_orders_are_equal():
    a, b = Position.from_moves("1234"), Position.from_moves("3214")
    assert a == b and a.key() == b.key()
    assert Position.from_moves("1243").key() != a.key()


def test_mirror_involution():
    p = Position.from_moves("1223433454")
    assert p.mirror() != p
    assert p.mirror() == Position.from_moves("7665455434")
    assert p.mirror().mirror() == p


def test_planes_roundtrip():
    planes = Position.from_moves("44").to_planes()
    expected = np.zeros((2, 6, 7), dtype=np.float32)
    expected[0, 0, 3] = 1  # first player, to move again, has the bottom stone
    expected[1, 1, 3] = 1  # second player's stone sits on top of it
    assert planes.dtype == np.float32
    np.testing.assert_array_equal(planes, expected)


def test_str_draws_the_board_with_the_bottom_row_last():
    rows = str(Position.from_moves("44")).splitlines()
    assert len(rows) == 6
    assert rows[-1] == "...X..."
    assert rows[-2] == "...O..."


@settings(max_examples=300, deadline=None)
@given(st.lists(st.integers(0, 41), max_size=42))
def test_matches_naive_board(picks):
    naive, pos = NaiveBoard(), Position.from_moves("")
    for pick in picks:
        legal = naive.legal()
        assert pos.legal_moves() == legal
        if not legal:
            break
        col = legal[pick % len(legal)]
        assert pos.is_winning_move(col) == naive.would_win(col)
        naive.play(col)
        pos = pos.play(col)
        assert pos.moves == naive.moves
        assert pos.last_player_won() == bool(naive.winner)
        assert pos.is_draw() == naive.is_draw()
        assert pos.is_terminal() == (bool(naive.winner) or naive.is_draw())
        np.testing.assert_array_equal(pos.to_planes(), np.array(naive.planes(), dtype=np.float32))
