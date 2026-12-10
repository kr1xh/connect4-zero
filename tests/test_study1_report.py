import json

import numpy as np
import pytest

from c4zero import bench
from c4zero.game import WIDTH
from experiments import baselines, learning_curve
from test_baselines_study import result as baseline_result
from test_baselines_study import write as write_baselines
from test_learning_curve import outcome_rows

BANDS = ("4-9", "10-19", "20-29", "30+")


def grade(generation, value, sims=50, kept=0.5, error=0.6):
    band = {"value": value, "exact": value / 2, "n": 10}
    conv = {"win_kept": kept, "draw_kept": kept / 2, "n_win": 5, "n_draw": 5}
    raw = {"value": 0.11, "exact": 0.05, "n": 10}  # unlike the search numbers, so a mix-up shows
    raw_conv = {"win_kept": 0.01, "draw_kept": 0.02, "n_win": 5, "n_draw": 5}
    return {"generation": generation, "sims": sims, "conversion_positions": 5,
            "accuracy": {"policy": {b: raw for b in BANDS}, "search": {b: band for b in BANDS}},
            "calibration": {"mse": {"all": error}}, "conversion": {"policy": raw_conv, "search": conv}, "seconds": 1.0}


def write_run(root, grades, folder="eval", name="t"):
    out = root / "results" / name / folder
    out.mkdir(parents=True, exist_ok=True)
    for g in grades:
        (out / f"gen_{g['generation']:03d}.json").write_text(json.dumps(g), encoding="utf-8")


def write_metrics(root, generations, name="t"):
    lines = [{"generation": g, "games": 100 * (g + 1), "selfplay_seconds": 30.0 * g, "train_seconds": 30.0 * g}
             for g in generations]
    (root / "results" / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")


@pytest.fixture
def study(tmp_path):
    write_baselines(tmp_path / "results" / "baselines", baseline_result("rollout", 0.9, 0.75))
    write_run(tmp_path, [grade(0, 0.6, error=0.9), grade(5, 0.7, kept=0.6, error=0.7), grade(9, 0.8, kept=0.7, error=0.5)])
    write_run(tmp_path, [grade(9, 0.85, sims=1000, kept=0.8, error=0.5)], folder="eval-1000")
    write_metrics(tmp_path, range(10))
    bench.append_rows(tmp_path / "positions.tsv", outcome_rows())
    (tmp_path / "REPORT.md").write_text(f"top\n{learning_curve.BEGIN}\nold\n{learning_curve.END}\nend\n", encoding="utf-8")
    return tmp_path


def test_series_joins_each_grade_to_the_games_and_minutes_trained_by_then(study):
    series = learning_curve.series(learning_curve.load_grades(study / "results" / "t" / "eval"),
                                   study / "results" / "t.jsonl")
    assert series["generation"] == [0, 5, 9]
    assert series["games"] == [100, 600, 1000]
    assert series["minutes"] == [0.0, 5.0, 9.0]
    assert series["value"]["4-9"] == [60.0, 70.0, 80.0]
    assert series["wins_kept"] == [50.0, 60.0, 70.0] and series["draws_held"] == [25.0, 30.0, 35.0]
    assert series["error"] == [0.9, 0.7, 0.5]


def test_a_grade_without_training_metrics_is_an_error(study):
    write_run(study, [grade(12, 0.9)])
    with pytest.raises(ValueError, match="generation 12"):
        learning_curve.series(learning_curve.load_grades(study / "results" / "t" / "eval"), study / "results" / "t.jsonl")


def test_the_value_error_of_always_answering_draw_is_the_share_of_decided_positions():
    assert learning_curve.always_draw_error(outcome_rows()) == 0.75


def test_table_adds_the_net_at_each_simulation_count_under_the_baselines():
    rollout = baseline_result("rollout", 0.9, 0.75)
    lines = learning_curve.table([rollout], [grade(9, 0.8), grade(9, 0.85, sims=1000, kept=0.8)]).strip().splitlines()
    assert lines[0].startswith("| Player | 4–9 | 10–19 | 20–29 | 30+ | Wins kept | Draws held |")
    assert lines[2].startswith("| Pure-rollout MCTS, 1,000 simulations | 90.0 / 45.0 |")
    assert lines[3] == "| Trained net, 50 simulations | " + " | ".join(["80.0 / 40.0"] * 4) + " | 50.0 | 25.0 |"
    assert lines[4].startswith("| Trained net, 1,000 simulations | 85.0 / 42.5 |") and lines[4].endswith("| 80.0 | 40.0 |")


def test_replot_draws_the_figure_and_the_table_without_grading(study, monkeypatch):
    monkeypatch.setattr(learning_curve, "grade", lambda *a, **k: (_ for _ in ()).throw(AssertionError("graded")))
    learning_curve.main(["--replot", "--name", "t", "--root", str(study), "--bench", str(study / "positions.tsv"),
                         "--compare", "eval-1000"])
    assert (study / "docs" / "figures" / "learning_curve.png").stat().st_size > 20_000
    report = (study / "REPORT.md").read_text(encoding="utf-8")
    assert report.startswith("top\n") and report.endswith("end\n") and "old" not in report
    assert "| Trained net, 1,000 simulations | 85.0 / 42.5 |" in report and "| Trained net, 50 simulations | 80.0 / 40.0 |" in report


def test_replot_without_the_baseline_results_fails(study):
    (study / "results" / "baselines" / "rollout.json").unlink()
    with pytest.raises(FileNotFoundError):
        learning_curve.main(["--replot", "--name", "t", "--root", str(study), "--bench", str(study / "positions.tsv")])


def test_update_report_takes_its_own_markers(tmp_path):
    report = tmp_path / "REPORT.md"
    report.write_text(f"{baselines.BEGIN}\nkeep\n{baselines.END}\n[[\nold\n]]\n", encoding="utf-8")
    baselines.update_report(report, "new\n", "[[", "]]")
    assert report.read_text(encoding="utf-8") == f"{baselines.BEGIN}\nkeep\n{baselines.END}\n[[\nnew\n]]\n"


def test_a_folder_without_grades_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="gen_"):
        learning_curve.load_grades(tmp_path)
