import json

import pytest

from experiments import learning_curve, study2

BANDS = ("4-9", "10-19", "20-29", "30+")
N = {"4-9": 500, "10-19": 1000, "20-29": 1000, "30+": 1000}
GENS, BUDGETS, CONV = (1, 2, 3), (10, 20), (10,)
POLICY = {1: 0.5, 2: 0.6, 3: 0.7}
GAIN = {10: {1: 0.20, 2: 0.15, 3: 0.10}, 20: {1: 0.25, 2: 0.20, 3: 0.19}}


def accuracy(value):
    return {b: {"value": value, "exact": value / 2, "n": N[b]} for b in BANDS}


def grade(generation, sims, conversion=0):
    kept = {"win_kept": 0.5 + sims / 100, "draw_kept": 0.4, "n_win": conversion, "n_draw": conversion} if conversion else \
        {"win_kept": None, "draw_kept": None, "n_win": 0, "n_draw": 0}
    raw = {"win_kept": 0.1, "draw_kept": 0.2, "n_win": conversion, "n_draw": conversion} if conversion else kept
    return {"generation": generation, "sims": sims, "conversion_positions": conversion,
            "accuracy": {"policy": accuracy(POLICY[generation]), "search": accuracy(POLICY[generation] + GAIN[sims][generation])},
            "calibration": {"mse": {"all": 0.5}}, "conversion": {"policy": raw, "search": kept}}


def put(root, folder, *grades, name="t"):
    out = root / "results" / name / folder
    out.mkdir(parents=True, exist_ok=True)
    for g in grades:
        (out / f"gen_{g['generation']:03d}.json").write_text(json.dumps(g), encoding="utf-8")


@pytest.fixture
def study(tmp_path):
    for s in BUDGETS:
        put(tmp_path, study2.acc_folder(s), *(grade(g, s) for g in GENS))
    for s in CONV:
        put(tmp_path, study2.conv_folder(s), grade(GENS[-1], s, conversion=5))
    rollout = {"agent": "rollout", "sims": 1000, "accuracy": accuracy(0.9), "conversion": {"win_kept": 0.88, "draw_kept": 0.84},
               "seconds": 1.0}
    (tmp_path / "results" / "baselines").mkdir(parents=True)
    (tmp_path / "results" / "baselines" / "rollout.json").write_text(json.dumps(rollout), encoding="utf-8")
    (tmp_path / "REPORT.md").write_text("top\n" + "".join(f"{b}\nold\n{e}\n" for b, e in study2.MARKERS.values()) + "end\n",
                                        encoding="utf-8")
    return tmp_path


class Recorder:
    def __init__(self, failures=0, error=OSError("busy")):
        self.calls, self.failures, self.error = [], failures, error

    def __call__(self, argv):
        self.calls.append(argv)
        if len(self.calls) <= self.failures:
            raise self.error


def run(monkeypatch, recorder, **kwargs):
    monkeypatch.setattr(learning_curve, "main", recorder)
    waited = []
    study2.run("t", generations=GENS, budgets=BUDGETS, conversion_budgets=CONV, root="r", wait=waited.append, **kwargs)
    return waited


def option(argv, flag):
    return argv[argv.index(flag) + 1]


def test_run_grades_each_budget_from_cheap_to_costly_and_plays_out_only_the_final_net(monkeypatch):
    recorder = Recorder()
    run(monkeypatch, recorder)
    assert [(option(a, "--out"), option(a, "--conversion")) for a in recorder.calls] == [
        ("study2-s10", "0"), ("study2-conv-s10", "200"), ("study2-s20", "0")]
    assert [a[a.index("--generations") + 1:a.index("--sims")] for a in recorder.calls] == [["1", "2", "3"], ["3"], ["1", "2", "3"]]
    assert all(option(a, "--name") == "t" and option(a, "--root") == "r" for a in recorder.calls)


def test_zero_simulations_are_never_asked_for_because_search_with_none_does_not_play_the_policy(monkeypatch):
    recorder = Recorder()
    run(monkeypatch, recorder)
    assert all(option(a, "--sims") != "0" for a in recorder.calls)
    with pytest.raises(ValueError, match="raw policy"):
        study2.run("t", budgets=(0, 10), wait=lambda s: None)


def test_a_failed_grade_is_tried_again_after_a_pause_and_gives_up_after_the_attempts(monkeypatch):
    recorder = Recorder(failures=2)
    assert run(monkeypatch, recorder) == [study2.PAUSE_SECONDS] * 2 and len(recorder.calls) == 5
    with pytest.raises(OSError, match="busy"):
        run(monkeypatch, Recorder(failures=99), attempts=3)


def test_every_failed_grade_prints_where_it_failed(monkeypatch, capsys):
    run(monkeypatch, Recorder(failures=2))
    err = capsys.readouterr().err
    assert err.count("Traceback (most recent call last)") == 2 and err.count("OSError: busy") == 2


def test_an_interrupt_is_not_retried(monkeypatch):
    recorder = Recorder(failures=1, error=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        run(monkeypatch, recorder)
    assert len(recorder.calls) == 1


def test_load_reads_the_raw_policy_once_per_checkpoint_and_the_search_at_each_budget(study):
    data = study2.load(study, "t", GENS, BUDGETS, CONV)
    assert data["policy"][2]["10-19"]["value"] == 0.6
    assert data["search"][(3, 20)]["4-9"]["value"] == pytest.approx(0.89)
    assert data["conversion"][10]["search"]["win_kept"] == pytest.approx(0.6) and data["conversion"][10]["policy"]["win_kept"] == 0.1


def test_a_missing_grade_is_an_error(study):
    (study / "results" / "t" / "study2-s20" / "gen_002.json").unlink()
    with pytest.raises(FileNotFoundError, match="gen_002"):
        study2.load(study, "t", GENS, BUDGETS, CONV)


@pytest.mark.parametrize("early_search, final_search, expected", [
    (0.80, 0.97, "no clear change"),  # the gain moves from 30 to 27 points, under 2 standard errors
    (0.90, 0.75, "shrinks"), (0.60, 0.95, "grows")])
def test_the_gain_verdict_needs_a_difference_of_more_than_two_standard_errors(early_search, final_search, expected):
    verdict, difference = study2.verdict((0.5, early_search), (0.7, final_search), 1000)
    assert verdict == expected
    assert difference == pytest.approx((final_search - 0.7) - (early_search - 0.5))


def test_the_variance_of_both_checkpoints_counts():
    early, final = (0.02, 0.05), (0.5, 0.57)  # a clear change if only the early, near-certain accuracies counted
    assert study2.verdict(early, final, 1000)[0] == "no clear change"


def test_the_same_change_is_clear_on_1000_positions_and_not_on_100():
    early, final = (0.5, 0.80), (0.7, 0.88)  # the gain falls by 12 points
    assert study2.verdict(early, final, 1000)[0] == "shrinks"
    assert study2.verdict(early, final, 100)[0] == "no clear change"


def test_tables_have_a_row_per_budget_with_the_raw_policy_first(study):
    data = study2.load(study, "t", GENS, BUDGETS, CONV)
    lines = study2.accuracy_table(data, GENS, BUDGETS).strip().splitlines()
    assert lines[0].startswith("| Checkpoint | Search | 4–9 | 10–19 | 20–29 | 30+ |")
    assert lines[2].startswith("| Generation 1 | Raw policy | 50.0 / 25.0 |")
    assert lines[3].startswith("| Generation 1 | 10 simulations | 70.0 / 35.0 |")
    assert len(lines) == 2 + len(GENS) * (1 + len(BUDGETS))
    gain = study2.gain_table(data, GENS, BUDGETS, "value").strip().splitlines()
    assert gain[2].startswith("| 10 simulations | +20.0 → +10.0 (shrinks) |")
    # plies 4–9 have 500 positions, so a 6-point fall is within 2 standard errors there and clear on the others
    assert gain[3].startswith("| 20 simulations | +25.0 → +19.0 (no clear change) | +25.0 → +19.0 (shrinks) |")
    conversion = study2.conversion_table(data, GENS[-1], CONV).strip().splitlines()
    assert conversion[2] == "| Raw policy | 10.0 | 20.0 |" and conversion[3] == "| 10 simulations | 60.0 | 40.0 |"


def test_replot_draws_the_figure_and_all_four_tables_without_grading(study, monkeypatch):
    monkeypatch.setattr(learning_curve, "main", lambda argv: (_ for _ in ()).throw(AssertionError("graded")))
    study2.main(["--replot", "--name", "t", "--root", str(study), "--generations", "1", "2", "3", "--budgets", "10", "20",
                 "--conversion-budgets", "10"])
    assert (study / "docs" / "figures" / "search_vs_net.png").stat().st_size > 20_000
    report = (study / "REPORT.md").read_text(encoding="utf-8")
    assert report.startswith("top\n") and report.endswith("end\n") and "old" not in report
    assert "| Generation 3 | 20 simulations | 89.0 / 44.5 |" in report and "(shrinks)" in report and "| Raw policy | 10.0 | 20.0 |" in report


def test_replot_without_the_baseline_results_fails(study):
    (study / "results" / "baselines" / "rollout.json").unlink()
    with pytest.raises(FileNotFoundError):
        study2.main(["--replot", "--name", "t", "--root", str(study), "--generations", "1", "2", "3", "--budgets", "10", "20",
                     "--conversion-budgets", "10"])


def test_replot_survives_a_console_that_cannot_print_the_arrow(study, monkeypatch):
    import io
    import sys
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="cp1252"))  # the Windows console
    study2.main(["--replot", "--name", "t", "--root", str(study), "--generations", "1", "2", "3", "--budgets", "10", "20",
                 "--conversion-budgets", "10"])
    assert "→" in (study / "REPORT.md").read_text(encoding="utf-8")
