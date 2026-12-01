import json

import pytest

from experiments import baselines


def result(agent: str, value: float, kept: float | None) -> dict:
    band = {"value": value, "exact": value / 2, "n": 10}
    conv = None if kept is None else {"win_kept": kept, "draw_kept": 1 - kept, "n_win": 5, "n_draw": 5}
    return {"agent": agent, "sims": None, "limit": None, "seed": 0, "seconds": 61.0,
            "accuracy": {"4-9": band, "10-19": band, "20-29": band, "30+": band}, "conversion": conv}


def write(results_dir, *results):
    results_dir.mkdir(parents=True, exist_ok=True)
    for r in results:
        (results_dir / f"{r['agent']}.json").write_text(json.dumps(r), encoding="utf-8")


def test_table_has_a_row_per_agent_with_value_and_exact():
    table = baselines.table([result("random", 0.5, 0.25), result("heuristic", 0.8, None)])
    lines = table.strip().splitlines()
    assert lines[0].startswith("| Agent | 4–9 | 10–19 | 20–29 | 30+ |")
    assert lines[2].startswith("| Random | 50.0 / 25.0 | 50.0 / 25.0 | 50.0 / 25.0 | 50.0 / 25.0 | 25.0 | 75.0 |")
    assert lines[3].startswith("| One-ply heuristic | 80.0 / 40.0 |")
    assert "| – | – |" in lines[3]


def test_update_report_replaces_only_between_markers(tmp_path):
    report = tmp_path / "REPORT.md"
    report.write_text(f"intro\n{baselines.BEGIN}\nold\n{baselines.END}\noutro\n", encoding="utf-8")
    baselines.update_report(report, "| new |\n")
    assert report.read_text(encoding="utf-8") == f"intro\n{baselines.BEGIN}\n| new |\n{baselines.END}\noutro\n"


def test_replot_writes_figure_and_report_without_evaluating(tmp_path, monkeypatch):
    monkeypatch.setattr(baselines.bench, "evaluate", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    write(tmp_path / "results" / "baselines", result("random", 0.5, 0.25), result("heuristic", 0.8, 0.5),
          result("rollout", 0.9, 0.75))
    (tmp_path / "REPORT.md").write_text(f"{baselines.BEGIN}\n{baselines.END}\n", encoding="utf-8")
    baselines.main(["--replot", "--out-dir", str(tmp_path)])
    assert (tmp_path / "docs" / "figures" / "baselines.png").stat().st_size > 10_000
    assert "| Pure-rollout MCTS, 1,000 simulations | 90.0 / 45.0 |" in (tmp_path / "REPORT.md").read_text(encoding="utf-8")


def test_replot_with_a_missing_result_fails_instead_of_running(tmp_path, monkeypatch):
    monkeypatch.setattr(baselines.bench, "evaluate", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")))
    write(tmp_path / "results" / "baselines", result("random", 0.5, 0.25))
    with pytest.raises(FileNotFoundError):
        baselines.main(["--replot", "--out-dir", str(tmp_path)])


def test_run_evaluates_only_the_agents_without_results(tmp_path, monkeypatch):
    calls = []

    def fake_evaluate(name, bench_path, out, **kwargs):
        calls.append(name)
        write(tmp_path / "results" / "baselines", result(name, 0.6, 0.5))

    monkeypatch.setattr(baselines.bench, "evaluate", fake_evaluate)
    write(tmp_path / "results" / "baselines", result("random", 0.5, 0.25))
    (tmp_path / "REPORT.md").write_text(f"{baselines.BEGIN}\n{baselines.END}\n", encoding="utf-8")
    baselines.main(["--out-dir", str(tmp_path)])
    assert calls == ["heuristic", "rollout"]
