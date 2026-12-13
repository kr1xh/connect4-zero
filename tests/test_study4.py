import pytest
import torch

from c4zero import bench
from c4zero.game import HEIGHT, WIDTH, Position
from c4zero.net import PolicyValueNet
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


def record(band="10-19", value=0.0, truth=0, tags=("no threat",)):
    return {"band": band, "tags": list(tags), "value": value, "truth": truth, "error": abs(value - truth),
            "miss": abs(value - truth) >= 1.0}


def test_stats_gives_the_mean_squared_error_and_the_miss_share():
    records = [record(value=0.5, truth=1), record(value=-0.5, truth=1), record(value=0.9, truth=0), record(value=1.0, truth=0)]
    result = study4.stats(records)
    assert result["n"] == 4
    assert result["mse"] == pytest.approx((0.25 + 2.25 + 0.81 + 1.0) / 4)
    assert result["miss"] == pytest.approx(0.5)


def test_stats_of_nothing_is_empty_not_an_error():
    assert study4.stats([]) == {"n": 0, "mse": None, "miss": None}


def test_a_miss_needs_an_error_of_at_least_one():
    rows = [bench.Row("4", 5, [1, 0, 0, 0, 0, 0, 0], False, False)]
    miss = study4.make_record(rows[0], value=0.0)
    assert miss["truth"] == 1 and miss["error"] == 1.0 and miss["miss"]
    assert not study4.make_record(rows[0], value=0.01)["miss"]
    draw = bench.Row("4", 5, [0, 0, 0, -1, 0, 0, 0], False, False)
    assert study4.make_record(draw, value=0.9)["truth"] == 0 and not study4.make_record(draw, value=0.9)["miss"]
    loss = bench.Row("4", 5, [-3, -3, None, -4, -3, -3, -3], False, False)
    assert study4.make_record(loss, value=0.5)["truth"] == -1 and study4.make_record(loss, value=0.5)["miss"]


def test_verdict_applies_the_two_standard_error_rule():
    overall = {"n": 3500, "miss": 0.10}
    assert study4.verdict({"n": 400, "miss": 0.30}, overall) == "higher"
    assert study4.verdict({"n": 400, "miss": 0.11}, overall) == ""
    assert study4.verdict({"n": 400, "miss": 0.01}, overall) == "lower"
    assert study4.verdict({"n": 29, "miss": 0.90}, overall) == "untested"
    assert study4.verdict({"n": 30, "miss": 0.90}, overall) == "higher"
    assert study4.verdict({"n": 0, "miss": None}, overall) == "untested"
    assert study4.verdict({"n": 400, "miss": 0.5}, {"n": 3500, "miss": 0.0}) == "n/a"
    assert study4.verdict({"n": 400, "miss": 0.5}, {"n": 3500, "miss": 1.0}) == "n/a"


def test_the_two_standard_error_edge():
    overall = {"n": 3500, "miss": 0.10}
    edge = 2 * (0.1 * 0.9 / 400) ** 0.5
    assert study4.verdict({"n": 400, "miss": 0.10 + edge * 1.01}, overall) == "higher"
    assert study4.verdict({"n": 400, "miss": 0.10 + edge * 0.99}, overall) == ""


def test_evaluate_gives_one_record_per_row_with_the_solver_outcome():
    torch.manual_seed(0)
    rows = bench.load_bench()[:12]
    records = study4.evaluate(PolicyValueNet(4, 1), rows)
    assert len(records) == 12
    for rec, row in zip(records, rows):
        best = max(s for s in row.scores if s is not None)
        assert rec["truth"] == (best > 0) - (best < 0)
        assert rec["band"] == bench.band_of(row.ply) and rec["tags"] == study4.tags(row)
        assert -1 <= rec["value"] <= 1
        assert rec["error"] == pytest.approx(abs(rec["value"] - rec["truth"]))
        assert rec["miss"] == (rec["error"] >= 1.0)
