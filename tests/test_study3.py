from dataclasses import replace

import pytest

from c4zero import train
from experiments import gumbel_check, learning_curve, study1, study3
from test_train import small_bench

TINY = train.Config(workers=1, games=2, sims=2, steps=1, batch_size=4, window=2, eval_limit=2, eval_sims=2,
                    filters=4, blocks=1)


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    """study1.run leaves generations 0 and 1 on disk; gumbel_check.main is recorded."""
    trained, checked = [], []

    def fake_train(name, minutes, every=25, conversion=200, attempts=5, root=".", config=None, wait=None):
        trained.append({"name": name, "minutes": minutes, "every": every, "conversion": conversion,
                        "root": str(root), "config": config})
        folder = tmp_path / "models" / name
        folder.mkdir(parents=True, exist_ok=True)
        for generation in (0, 1):
            (folder / f"gen_{generation:03d}.pt").write_bytes(b"")

    monkeypatch.setattr(study1, "run", fake_train)
    monkeypatch.setattr(gumbel_check, "main", lambda argv: checked.append(argv))
    return trained, checked


def test_eight_runs_one_per_search_and_budget_in_budget_order(tmp_path, fakes):
    trained, _ = fakes
    study3.run(30, root=tmp_path)
    assert [t["name"] for t in trained] == ["s3-puct-2", "s3-gumbel-2", "s3-puct-4", "s3-gumbel-4",
                                            "s3-puct-8", "s3-gumbel-8", "s3-puct-16", "s3-gumbel-16"]
    assert [(t["config"].sims, t["config"].search) for t in trained] == [(n, s) for n in (2, 4, 8, 16)
                                                                         for s in ("puct", "gumbel")]


def test_each_run_gets_the_time_budget_and_grades_only_its_first_and_last_generation(tmp_path, fakes):
    trained, _ = fakes
    study3.run(30, root=tmp_path)
    assert {(t["minutes"], t["every"], t["conversion"], t["root"]) for t in trained} == {
        (30, study1.NO_LIMIT, study3.CONVERSION, str(tmp_path))}


def test_every_run_differs_from_the_defaults_only_in_search_and_budget(tmp_path, fakes):
    trained, _ = fakes
    study3.run(30, runs=[("gumbel", 8)], root=tmp_path)
    assert [t["config"] for t in trained] == [replace(train.Config(), sims=8, search="gumbel")]


def test_the_last_generation_is_graded_by_both_searches_at_the_runs_own_budget(tmp_path, fakes):
    _, checked = fakes
    study3.run(30, runs=[("gumbel", 8)], root=tmp_path, config=replace(train.Config(), bench="other.tsv"))
    assert checked == [["--name", "s3-gumbel-8", "--generation", "1", "--budgets", "8", "--root", str(tmp_path),
                        "--bench", "other.tsv"]]


def test_a_finished_run_is_skipped_and_an_unfinished_one_resumes(tmp_path, fakes):
    trained, checked = fakes
    study3.run(30, runs=[("puct", 2)], root=tmp_path)
    assert len(trained) == len(checked) == 1
    done = tmp_path / "results" / "s3-puct-2" / "gumbel-check"
    done.mkdir(parents=True)
    (done / "gen_001.json").write_text("{}", encoding="utf-8")
    study3.run(30, runs=[("puct", 2), ("gumbel", 2)], root=tmp_path)
    assert [t["name"] for t in trained] == ["s3-puct-2", "s3-gumbel-2"]  # puct-2 not trained again
    # a longer budget adds generations, so the old check no longer counts: it resumes
    (tmp_path / "models" / "s3-puct-2" / "gen_002.pt").write_bytes(b"")
    study3.run(45, runs=[("puct", 2)], root=tmp_path)
    assert [t["name"] for t in trained] == ["s3-puct-2", "s3-gumbel-2", "s3-puct-2"]


def test_an_unknown_search_in_the_run_list_is_refused_before_training(tmp_path, fakes):
    trained, _ = fakes
    with pytest.raises(ValueError, match="search"):
        study3.run(30, runs=[("puct", 2), ("alphabeta", 2)], root=tmp_path)
    assert trained == []


def test_a_whole_tiny_run_trains_grades_and_writes_the_own_search_check(tmp_path, monkeypatch):
    path = small_bench(tmp_path / "positions.tsv")
    result = {"calibration": {"mse": {"all": 0.5}}, "conversion": {"search": {"win_kept": 0.5}}}
    monkeypatch.setattr(learning_curve, "grade", lambda model, rows, sims, positions: result)
    config = replace(TINY, bench=str(path))
    study3.run(1e-9, runs=[("gumbel", 2)], root=tmp_path, config=config)
    check = tmp_path / "results" / "s3-gumbel-2" / "gumbel-check" / "gen_000.json"
    first = check.stat().st_mtime_ns
    study3.run(1e-9, runs=[("gumbel", 2)], root=tmp_path, config=config)
    assert check.stat().st_mtime_ns == first  # the second call found nothing to do


def test_a_run_that_stopped_before_its_first_generation_is_started_again(tmp_path, fakes):
    trained, _ = fakes
    (tmp_path / "models" / "s3-puct-2").mkdir(parents=True)  # train.run makes the folder first
    study3.run(30, runs=[("puct", 2)], root=tmp_path)
    assert [t["name"] for t in trained] == ["s3-puct-2"]


def test_the_command_line_sets_the_number_of_self_play_workers(monkeypatch):
    seen = []
    monkeypatch.setattr(study3, "run", lambda minutes, **kw: seen.append((minutes, kw["config"].workers)))
    study3.main(["--minutes", "30"])
    study3.main(["--minutes", "30", "--workers", "6"])
    assert seen == [(30, train.Config().workers), (30, 6)]
