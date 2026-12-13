import json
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


BANDS = ["4-9", "10-19", "20-29", "30+"]


def half(value, exact):
    return {b: {"value": value, "exact": exact, "n": 100} for b in BANDS}


def write_run(root, search, sims, generations, exact=0.5, minutes_each=0.5):
    """Saved files of one run: a metrics line per generation, the last grade and the own-search check."""
    name = study3.name_of(search, sims)
    results = root / "results"
    lines = [{"generation": g, "games": 192 * (g + 1), "selfplay_seconds": 20 * minutes_each * (g + 1),
              "train_seconds": 10 * minutes_each * (g + 1),
              "policy_loss": 1.5 - g / 10, "value_loss": 0.5 - g / 100, "game_length": 20.0 - g,
              "accuracy": {"policy": half(0.7, exact / 2), "search": half(0.8, exact + g / 1000)}}
             for g in range(generations)]
    results.mkdir(parents=True, exist_ok=True)
    (results / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    last = generations - 1
    for folder, body in (("eval", {"accuracy": {"policy": half(0.71, exact / 2), "search": half(0.81, exact)}}),
                         ("gumbel-check", {"policy": half(0.71, exact / 2),
                                           search: {str(sims): {"accuracy": half(0.9, 0.6), "seconds": 1.0}}})):
        (results / name / folder).mkdir(parents=True, exist_ok=True)
        (results / name / folder / f"gen_{last:03d}.json").write_text(json.dumps(body), encoding="utf-8")


@pytest.fixture
def saved(tmp_path):
    for sims, puct_gens, gumbel_gens in ((2, 6, 7), (4, 6, 5)):  # either search can be the longer run
        write_run(tmp_path, "puct", sims, puct_gens, exact=0.5)
        write_run(tmp_path, "gumbel", sims, gumbel_gens, exact=0.6)
    return tmp_path, study3.load(tmp_path, runs=[(s, n) for n in (2, 4) for s in ("puct", "gumbel")])


def test_a_rolling_mean_looks_back_over_at_most_k_generations():
    assert study3.rolling([1, 2, 3, 4], 2) == [1, 1.5, 2.5, 3.5]
    assert study3.rolling([5], 5) == [5]


def test_load_reads_each_runs_metrics_last_grade_and_own_search_check(saved):
    _, data = saved
    run = data[("gumbel", 4)]
    assert len(run["rows"]) == 5 and run["eval"]["accuracy"]["search"]["30+"]["exact"] == 0.6
    assert run["check"]["gumbel"]["4"]["accuracy"]["4-9"]["exact"] == 0.6


def test_the_curve_is_the_rolling_mean_of_exact_accuracy_over_games_and_minutes(saved):
    _, data = saved
    games, minutes, ys = study3.curve(data[("puct", 2)], "search", k=2)
    assert games == [192 * (g + 1) for g in range(6)]
    assert minutes == pytest.approx([0.25 * (g + 1) for g in range(6)])
    assert ys[0] == pytest.approx(50.0) and ys[1] == pytest.approx(50.05)


def test_the_final_tables_have_a_row_per_budget_and_search_in_that_order(saved):
    _, data = saved
    for which in ("policy", "search", "own"):
        rows = study3.final_table(data, which).splitlines()[2:]
        assert [r.split("|")[1:3] for r in rows] == [[" PUCT ", " 2 "], [" Gumbel ", " 2 "], [" PUCT ", " 4 "], [" Gumbel ", " 4 "]]
    own = study3.final_table(data, "own").splitlines()[2]
    assert "90.0 / 60.0" in own  # the check at the run's own budget, in its own search


def test_the_final_table_gives_games_minutes_and_value_over_exact_per_band(saved):
    _, data = saved
    first = study3.final_table(data, "search").splitlines()[2]
    assert first == "| PUCT | 2 | 1,152 | 1.5 | 81.0 / 50.0 | 81.0 / 50.0 | 81.0 / 50.0 | 81.0 / 50.0 |"


def test_the_common_table_compares_each_pair_at_the_last_generation_both_reached(saved):
    _, data = saved
    lines = study3.common_table(data, k=1).splitlines()
    assert lines[2].startswith("| 2 | 5 | 1,152 |") and lines[3].startswith("| 4 | 4 | 960 |")
    assert lines[2] == "| 2 | 5 | 1,152 | 25.0 | 30.0 | 50.5 | 60.5 |"


@pytest.fixture
def all_saved(tmp_path):
    for search, sims in study3.RUNS:
        write_run(tmp_path, search, sims, 4 + sims % 3, exact=0.5 if search == "puct" else 0.6)
    report = ["# Report"]
    for begin, end in study3.MARKERS.values():
        report += [begin, "old", end]
    (tmp_path / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return tmp_path


def test_replot_draws_both_figures_and_fills_every_table(all_saved, capsys):
    study3.replot(all_saved)
    for x in ("games", "minutes"):
        assert (all_saved / "docs" / "figures" / f"study3_{x}.png").stat().st_size > 1000
    report = (all_saved / "REPORT.md").read_text(encoding="utf-8")
    assert "old" not in report and report.count("| Gumbel | 16 |") == 4
    assert "| 16 |" in report.split(study3.MARKERS["common"][0])[1]
    section = lambda kind: report.split(study3.MARKERS[kind][0])[1].split(study3.MARKERS[kind][1])[0]
    order = [line.split("|")[1:3] for line in section("policy").strip().splitlines()[2:]]
    assert order[:3] == [[" PUCT ", " 2 "], [" Gumbel ", " 2 "], [" PUCT ", " 4 "]] and len(order) == 8
    assert "71.0 / 25.0" in section("policy") and "81.0 / 50.0" in section("search") and "90.0 / 60.0" in section("own")
    assert "two figures" in capsys.readouterr().out


def test_replot_is_what_the_command_line_does_with_the_flag(all_saved):
    study3.main(["--replot", "--root", str(all_saved)])
    assert (all_saved / "docs" / "figures" / "study3_games.png").exists()


def test_training_needs_its_time_budget(capsys):
    with pytest.raises(SystemExit):
        study3.main([])
    assert "--minutes" in capsys.readouterr().err


def test_the_health_table_gives_generations_games_game_length_and_value_loss_of_the_last_generation(saved):
    _, data = saved
    lines = study3.health_table(data).splitlines()
    assert lines[0].startswith("| Trained with | Simulations | Generations | Games | Game length |")
    assert lines[2] == "| PUCT | 2 | 6 | 1,152 | 15.0 | 0.450 |"
    assert [line.split("|")[1:3] for line in lines[2:]] == [[" PUCT ", " 2 "], [" Gumbel ", " 2 "], [" PUCT ", " 4 "], [" Gumbel ", " 4 "]]
