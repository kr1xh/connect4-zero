import pytest

from c4zero import bench
from c4zero.game import HEIGHT, WIDTH, Position
from experiments import study4


def board(picture: str) -> Position:
    """Six lines, top row first, seven characters each: x is the side to move, o the other, . empty."""
    lines = picture.split()
    assert len(lines) == HEIGHT and all(len(line) == WIDTH for line in lines)
    mine = theirs = 0
    for line_no, line in enumerate(lines):
        for col, char in enumerate(line):
            bit = 1 << (col * (HEIGHT + 1) + (HEIGHT - 1 - line_no))
            mine |= bit if char == "x" else 0
            theirs |= bit if char == "o" else 0
    return Position(mine, mine | theirs, (mine | theirs).bit_count())


def cell(col: int, row: int) -> int:
    """Bit of a cell, column 1-7 and row 1-6 from the bottom."""
    return 1 << ((col - 1) * (HEIGHT + 1) + row - 1)


EVEN = """
.......
.......
.......
.......
xxx....
ooo....
"""
ODD = """
.......
.......
.......
xxx....
xox....
oxo....
"""
BOTH = """
.......
.......
..o....
xxx....
xox.o..
oxo.xo.
"""


def test_a_hidden_threat_is_an_unplayable_cell_that_would_complete_four():
    pos = board(EVEN)
    assert study4.hidden_threats(pos.current, pos.mask) == cell(4, 2)


def test_a_playable_threat_is_not_hidden():
    pos = board(EVEN)
    assert study4.hidden_threats(pos.current ^ pos.mask, pos.mask) == 0


def test_the_row_number_decides_odd_or_even():
    assert study4.position_tags(board(EVEN), False, False) == ["mover even threat"]
    assert study4.position_tags(board(ODD), False, False) == ["mover odd threat"]


def test_both_sides_with_the_same_hidden_cell_are_tagged_both_ways():
    pos = board(BOTH)
    assert study4.hidden_threats(pos.current, pos.mask) == cell(4, 3)
    assert study4.hidden_threats(pos.current ^ pos.mask, pos.mask) == cell(4, 3)
    assert study4.position_tags(pos, False, False) == ["mover odd threat", "opponent odd threat"]


def test_the_row_flags_become_tags_and_come_first_in_tag_order():
    assert study4.position_tags(board(EVEN), True, True) == ["immediate win", "must block", "mover even threat"]


def test_a_quiet_position_has_the_no_threat_tag():
    assert study4.position_tags(Position.from_moves("4"), False, False) == ["no threat"]


def test_tags_of_a_row_use_its_flags():
    row = bench.Row("44", 2, [0] * 7, immediate_win=True, must_block=False)
    assert study4.tags(row) == ["immediate win"]
    row = bench.Row("44", 2, [0] * 7, immediate_win=False, must_block=True)
    assert study4.tags(row) == ["must block"]


def test_a_position_and_its_mirror_get_the_same_tags():
    rows = bench.load_bench()[::35]
    assert len(rows) >= 90
    for row in rows:
        mirrored = bench.Row("".join(str(8 - int(c)) for c in row.moves), row.ply, row.scores[::-1],
                             row.immediate_win, row.must_block)
        assert study4.tags(row) == study4.tags(mirrored), row.moves


def test_tag_names_are_in_the_fixed_order():
    assert study4.TAGS == ("immediate win", "must block", "mover odd threat", "mover even threat",
                           "opponent odd threat", "opponent even threat", "no threat")


@pytest.mark.parametrize("name", study4.TAGS)
def test_every_tag_occurs_somewhere_in_the_benchmark(name):
    rows = bench.load_bench()
    assert any(name in study4.tags(row) for row in rows)
