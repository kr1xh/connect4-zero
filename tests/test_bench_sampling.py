import random
import time

import pytest

from c4zero import bench
from c4zero.bench import BANDS, Row
from c4zero.game import Position


def fake_scores(pos: Position) -> list[int | None]:
    """Stand-in for the solver: about half the positions get identical scores for every move."""
    flat = pos.key() % 2 == 0
    return [None if not pos.can_play(c) else 0 if flat else c - 3 for c in range(7)]


def stuck_scores(pos: Position) -> list[int | None]:
    time.sleep(120)
    return fake_scores(pos)


def canonical(moves: str) -> int:
    pos = Position.from_moves(moves)
    return min(pos.key(), pos.mirror().key())


def test_sampler_respects_band():
    for lo, hi in BANDS.values():
        for moves in bench.sample_positions((lo, hi), 30, seed=1, scorer=fake_scores):
            assert lo <= len(moves) <= hi


def test_sampler_is_deterministic():
    first = bench.sample_positions(BANDS["10-19"], 40, seed=7, scorer=fake_scores)
    assert first == bench.sample_positions(BANDS["10-19"], 40, seed=7, scorer=fake_scores)
    assert first != bench.sample_positions(BANDS["10-19"], 40, seed=8, scorer=fake_scores)


def test_sampler_skips_terminal_and_decision_free():
    for moves in bench.sample_positions(BANDS["30+"], 60, seed=3, scorer=fake_scores):
        pos = Position.from_moves(moves)
        assert not pos.is_terminal()
        assert len({s for s in fake_scores(pos) if s is not None}) > 1


def test_sampler_dedupes_mirrors():
    # Ply 4 has few distinct positions, so the games collide often.
    sample = bench.sample_positions((4, 4), 100, seed=0, scorer=fake_scores)
    assert len({canonical(m) for m in sample}) == len(sample) == 100


def test_sampler_gives_up_on_exhausted_band():
    # Ply 1 has 4 positions up to mirror images; asking for 10 must fail, not loop forever.
    with pytest.raises(RuntimeError, match="found only"):
        bench.sample_positions((1, 1), 10, seed=0, scorer=fake_scores)


def heuristic_share(moves: str) -> float:
    pos, hits = Position(), 0
    for ch in moves:
        hits += bench.heuristic_agent(pos) == int(ch) - 1
        pos = pos.play(int(ch) - 1)
    return hits / len(moves)


def test_sampling_games_mix_heuristic_and_random_play():
    greedy = [bench._play_game(random.Random(s), 0.0, 12) for s in range(5)]
    assert all(heuristic_share(m) == 1.0 for m in greedy)
    noisy = [bench._play_game(random.Random(s), 1.0, 12) for s in range(5)]
    assert sum(heuristic_share(m) for m in noisy) / 5 < 0.6


def test_heuristic_takes_win_then_blocks_then_center():
    assert bench.heuristic_agent(Position.from_moves("121212")) == 0   # three in column 1: win there
    assert bench.heuristic_agent(Position.from_moves("12121")) == 0    # opponent threatens column 1: block
    assert bench.heuristic_agent(Position.from_moves("")) == 3         # nothing forced: center


def test_flags():
    win = bench.label("121712", scorer=fake_scores)
    assert win.immediate_win and not win.must_block
    block = bench.label("12121", scorer=fake_scores)
    assert block.must_block and not block.immediate_win
    quiet = bench.label("44", scorer=fake_scores)
    assert not quiet.immediate_win and not quiet.must_block
    assert quiet.ply == 2 and quiet.scores == fake_scores(Position.from_moves("44"))


def test_tsv_roundtrip(tmp_path):
    rows = [
        Row("4453", 4, [1, -2, 0, 5, None, -18, 3], immediate_win=False, must_block=False),
        Row("121212", 6, [18, 0, 0, 0, 0, 0, 0], immediate_win=True, must_block=True),
        Row("12121", 5, [-3, -17, -17, None, -17, -17, -17], immediate_win=False, must_block=True),
    ]
    path = tmp_path / "bench" / "positions.tsv"   # folder does not exist yet
    bench.append_rows(path, rows[:1])
    bench.append_rows(path, rows[1:])
    assert bench.load_bench(path) == rows


def test_a_stuck_solver_ends_the_labelling_with_an_error_and_no_orphaned_workers(tmp_path):
    start = time.perf_counter()
    with pytest.raises(TimeoutError, match="10-19"):
        bench.label_band(tmp_path / "bench.tsv", "10-19", 5, seed=2, workers=2, scorer=stuck_scores, batch_timeout=2)
    assert time.perf_counter() - start < 60  # the workers are stopped, not waited for


def test_the_label_command_can_set_the_batch_timeout(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(bench, "label_band", lambda *args, **kwargs: seen.append(kwargs) or 0)
    base = ["label", "--band", "10-19", "--n", "5", "--out", str(tmp_path / "bench.tsv")]
    bench.main(base)
    bench.main([*base, "--batch-timeout", "90"])
    assert [kwargs["batch_timeout"] for kwargs in seen] == [bench.BATCH_TIMEOUT, 90]


def test_label_band_resumes(tmp_path):
    path = tmp_path / "bench.tsv"
    bench.label_band(path, "10-19", 5, seed=2, workers=1, scorer=fake_scores)
    first = bench.load_bench(path)
    bench.label_band(path, "10-19", 8, seed=2, workers=1, scorer=fake_scores)
    rows = bench.load_bench(path)
    assert rows[:5] == first and len(rows) == 8
    assert len({canonical(r.moves) for r in rows}) == 8
