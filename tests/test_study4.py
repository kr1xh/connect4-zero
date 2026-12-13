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


def record(band="10-19", value=0.0, truth=0, tags=("no threat",), score=0, ply=15):
    return {"band": band, "tags": list(tags), "value": value, "truth": truth, "error": abs(value - truth),
            "miss": abs(value - truth) >= 1.0, "score": score, "ply": ply}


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


def test_band_table_has_one_row_per_checkpoint_and_dashes_for_empty_bands():
    lines = study4.band_table({25: [record("4-9", 0.5, 1), record("4-9", -0.5, 1)], 463: [record("30+", 1.0, 1)]}).splitlines()
    assert lines[0] == "| Checkpoint | 4–9 | 10–19 | 20–29 | 30+ | All |"
    assert lines[2] == "| Generation 25 | 1.250 / 50.0 | – | – | – | 1.250 / 50.0 |"
    assert lines[3] == "| Generation 463 | – | – | – | 0.000 / 0.0 | 0.000 / 0.0 |"


def pattern_records():
    misses = [record("10-19", -0.5, 1, ("must block",)) for _ in range(15)]
    fine = [record("10-19", 1.0, 1, ("must block",)) for _ in range(15)]
    quiet_miss = [record("10-19", -0.5, 1) for _ in range(4)] + [record("4-9", -0.5, 1)]
    quiet = [record("10-19", 1.0, 1) for _ in range(36)] + [record("4-9", 1.0, 1) for _ in range(4)]
    return misses + fine + quiet_miss + quiet


def test_cross_table_shows_the_rate_and_the_row_count_per_band():
    lines = study4.cross_table(pattern_records()).splitlines()
    assert lines[0] == "| Pattern | 4–9 | 10–19 | 20–29 | 30+ |"
    by_name = {line.split(" | ")[0].lstrip("| "): line for line in lines[2:]}
    assert by_name["must block"] == "| must block | – (0) | 50.0 (30) | – (0) | – (0) |"
    assert by_name["no threat"] == "| no threat | – (5) | 10.0 (40) | – (0) | – (0) |"


REPORT = "\n".join(f"text {kind}\n<!-- study4-{kind}:begin -->\nold\n<!-- study4-{kind}:end -->\nafter {kind}"
                   for kind in ("bands", "outcomes", "patterns", "cross", "speed")) + "\n"


@pytest.fixture
def small_run(tmp_path, monkeypatch):
    from experiments import learning_curve

    rows = bench.load_bench()[::50]
    monkeypatch.setattr(study4.bench, "load_bench", lambda path=None: rows)
    monkeypatch.setattr(learning_curve, "load_model", lambda models, weights: PolicyValueNet(4, 1))
    (tmp_path / "REPORT.md").write_text(REPORT, encoding="utf-8")
    return tmp_path


def test_plot_writes_a_png(tmp_path):
    rows = bench.load_bench()[::50]
    records = study4.evaluate(PolicyValueNet(4, 1), rows)
    calibration = bench.calibration(study4.NetEvaluator(PolicyValueNet(4, 1)), rows)["bins"]
    path = tmp_path / "out" / "study4.png"
    study4.plot({25: records, 463: records}, {25: calibration, 463: calibration}, path)
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and path.stat().st_size > 5000


def test_main_writes_the_figure_and_fills_every_block_and_nothing_else(small_run):
    study4.main(["--root", str(small_run), "--generations", "3", "5"])
    assert (small_run / "docs" / "figures" / "study4.png").stat().st_size > 5000
    report = (small_run / "REPORT.md").read_text(encoding="utf-8")
    assert "old" not in report
    for kind in ("bands", "outcomes", "patterns", "cross", "speed"):
        assert f"text {kind}\n<!-- study4-{kind}:begin -->\n| " in report
        assert f"<!-- study4-{kind}:end -->\nafter {kind}\n" in report
    assert "| Generation 3 |" in report and "| Generation 5 |" in report


def test_main_refuses_a_report_with_a_missing_block(small_run):
    broken = REPORT.replace("<!-- study4-cross:begin -->", "")
    (small_run / "REPORT.md").write_text(broken, encoding="utf-8")
    with pytest.raises(ValueError, match="study4-cross"):
        study4.main(["--root", str(small_run), "--generations", "3"])
    assert (small_run / "REPORT.md").read_text(encoding="utf-8") == broken
    assert not (small_run / "docs").exists()


def test_the_pattern_and_speed_tables_describe_the_last_checkpoint_only(small_run):
    study4.main(["--root", str(small_run), "--generations", "3", "5"])
    report = (small_run / "REPORT.md").read_text(encoding="utf-8")
    assert report.count("| All rows |") == 1


def test_outcome_table_splits_by_the_true_outcome_and_never_calls_a_draw_a_miss():
    records = [record("10-19", -0.5, 1), record("10-19", 1.0, 1), record("10-19", 0.5, 0), record("10-19", 0.5, -1)]
    lines = study4.outcome_table({25: records}).splitlines()
    assert lines[0] == "| Checkpoint | Won | Drawn | Lost |"
    assert lines[2] == "| Generation 25 | 1.125 / 50.0 | 0.250 / – | 2.250 / 100.0 |"
    assert study4.outcome_table({25: []}).splitlines()[2] == "| Generation 25 | – | – | – |"


def mixed_records():
    """100 won rows (10 misses) and 100 lost rows (40 misses); the 60 'must block' rows are all lost, 24 of them misses."""
    won = [record(value=-0.4, truth=1) for _ in range(10)] + [record(value=1.0, truth=1) for _ in range(90)]
    block = [record(value=0.4, truth=-1, tags=("must block",)) for _ in range(24)] + \
        [record(value=-1.0, truth=-1, tags=("must block",)) for _ in range(36)]
    quiet_lost = [record(value=0.4, truth=-1) for _ in range(16)] + [record(value=-1.0, truth=-1) for _ in range(24)]
    return won + block + quiet_lost


def test_pattern_table_shows_the_outcome_mix_and_the_rate_that_mix_alone_would_give():
    lines = study4.pattern_table(mixed_records()).splitlines()
    assert lines[0] == ("| Pattern | Rows | Won % | Lost % | MSE | Confident misses % | Expected from outcome mix % "
                        "| Against all | Against expected |")
    by_name = {line.split(" | ")[0].lstrip("| "): line for line in lines[2:]}
    assert by_name["All rows"] == "| All rows | 200 | 50.0 | 50.0 | 0.490 | 25.0 | 25.0 | – | – |"
    # all lost, so more misses than overall, but exactly the rate lost positions have anyway
    assert by_name["must block"] == "| must block | 60 | 0.0 | 100.0 | 0.784 | 40.0 | 40.0 | higher | level |"
    assert by_name["no threat"] == "| no threat | 140 | 71.4 | 28.6 | 0.364 | 18.6 | 18.6 | level | level |"
    assert by_name["immediate win"] == "| immediate win | 0 | – | – | – | – | – | n < 30 | n < 30 |"
    assert [line.split(" | ")[0].lstrip("| ") for line in lines[2:]] == ["All rows", *study4.TAGS]


def test_a_tag_worse_than_its_outcome_mix_is_called_higher_against_expected():
    rows = mixed_records() + [record(value=0.4, truth=-1, tags=("opponent odd threat",)) for _ in range(40)]
    by_name = {line.split(" | ")[0].lstrip("| "): line for line in study4.pattern_table(rows).splitlines()}
    assert by_name["opponent odd threat"] == "| opponent odd threat | 40 | 0.0 | 100.0 | 1.960 | 100.0 | 57.1 | higher | higher |"


def test_speed_table_splits_within_one_ply_at_the_median_size_of_the_score():
    wins = [record("20-29", v, 1, score=s, ply=25) for v, s in [(0.9, 4), (0.9, 5), (0.5, 1), (0.7, 2), (0.0, 3)]]
    lines = study4.speed_table(wins).splitlines()
    assert lines[0] == "| Outcome | Band | Fast n | Slow n | Difference, fast minus slow |"
    assert lines[2:] == ["| win | 20–29 | 2 | 2 | 0.300 ± 0.100 |"]


def test_speed_table_does_not_compare_scores_across_plies():
    early = [record("20-29", v, 1, score=s, ply=21) for v, s in [(0.9, 9), (0.9, 9), (0.8, 8), (0.8, 8)]]
    late = [record("20-29", v, 1, score=s, ply=22) for v, s in [(0.5, 2), (0.5, 2), (0.4, 1), (0.4, 1)]]
    assert study4.speed_table(early + late).splitlines()[2:] == ["| win | 20–29 | 4 | 4 | 0.100 ± 0.000 |"]


def test_speed_table_weights_plies_by_how_many_rows_they_compare():
    one = [record("20-29", v, 1, score=s, ply=21) for v, s in [(0.9, 5), (0.9, 4), (0.5, 1), (0.5, 2)]]
    two = [record("20-29", v, 1, score=s, ply=22) for v, s in [(0.6, 7), (0.6, 8), (0.6, 9), (0.6, 10), (0.5, 1), (0.5, 2), (0.5, 3), (0.5, 4)]]
    assert study4.speed_table(one + two).splitlines()[2:] == ["| win | 20–29 | 6 | 6 | 0.200 ± 0.000 |"]


def test_speed_table_uses_the_size_of_a_loss_score_and_skips_thin_plies():
    losses = [record("30+", v, -1, score=s, ply=35) for v, s in [(-0.9, -5), (-0.8, -4), (-0.2, -1), (-0.4, -2), (0.0, -3)]]
    losses += [record("10-19", -0.5, -1, score=-2, ply=12)]
    losses += [record("30+", v, -1, score=s, ply=36) for v, s in [(-0.1, -5), (-0.3, -1), (-0.3, -2)]]  # one fast row
    lines = study4.speed_table(losses).splitlines()
    assert lines[2:] == ["| loss | 30+ | 2 | 2 | -0.550 ± 0.112 |"]


def test_drawn_rows_have_an_expected_miss_rate_of_zero():
    rows = [record(value=-0.4, truth=1) for _ in range(10)] + [record(value=1.0, truth=1) for _ in range(90)]
    rows += [record(value=0.0, truth=0, tags=("must block",)) for _ in range(100)]
    by_name = {line.split(" | ")[0].lstrip("| "): line for line in study4.pattern_table(rows).splitlines()}
    assert by_name["must block"] == "| must block | 100 | 0.0 | 0.0 | 0.000 | 0.0 | 0.0 | lower | – |"


def test_speed_standard_error_weights_each_plys_variance_by_its_weight():
    one = [record("20-29", v, 1, score=s, ply=21) for v, s in [(0.9, 5), (0.7, 4), (0.5, 1), (0.5, 2)]]
    two = [record("20-29", v, 1, score=s, ply=22)
           for v, s in [(0.9, 7), (0.7, 8), (0.9, 9), (0.7, 10), (0.5, 1), (0.5, 2), (0.5, 3), (0.5, 4)]]
    # weights 1 and 2; variances 0.01 and 0.01/3: sqrt(1 * 0.01 + 4 * 0.01 / 3) / 3
    assert study4.speed_table(one + two).splitlines()[2:] == ["| win | 20–29 | 6 | 6 | 0.300 ± 0.051 |"]
