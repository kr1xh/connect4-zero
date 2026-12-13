import inspect
import json

import pytest
import torch

from c4zero import bench, net, train
from c4zero.gumbel import run_gumbel
from experiments import gumbel_check
from test_bench_metrics import late_rows

BANDS = ("4-9", "10-19", "20-29", "30+")


@pytest.fixture(scope="module")
def late():
    return late_rows(2, 2)


@pytest.fixture
def run_dir(tmp_path, late):
    """A run folder with a tiny net saved as generation 7 and a stub benchmark that has only late positions."""
    bench.append_rows(tmp_path / "positions.tsv", late)
    models = tmp_path / "models" / "t"
    models.mkdir(parents=True)
    torch.manual_seed(0)
    torch.save(net.PolicyValueNet(filters=4, blocks=1).state_dict(), models / "gen_007.pt")
    train.save_checkpoint(models / "checkpoint.pt", {"config": {"filters": 4, "blocks": 1}})
    return tmp_path


def run(root, *extra):
    gumbel_check.main(["--name", "t", "--generation", "7", "--root", str(root), "--bench", str(root / "positions.tsv"),
                       *extra])


def saved(root):
    return json.loads((root / "results" / "t" / "gumbel-check" / "gen_007.json").read_text(encoding="utf-8"))


def test_writes_the_settings_and_a_result_per_search_and_budget(run_dir, capsys):
    run(run_dir, "--budgets", "2", "1", "--chunk", "3")
    data = saved(run_dir)
    defaults = inspect.signature(run_gumbel).parameters
    assert data["settings"] == {"generation": 7, "budgets": [1, 2], "chunk": 3, "bench": str(run_dir / "positions.tsv"),
                                "gumbel_scale": 0.0,
                                **{k: defaults[k].default for k in ("c_visit", "c_scale", "max_considered")}}
    assert set(data["policy"]) == {"30+"}
    for search in ("puct", "gumbel"):
        assert set(data[search]) == {"1", "2"}
        for result in data[search].values():
            assert set(result["accuracy"]) == {"30+"} and result["seconds"] >= 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("|")]
    assert len(lines) == 2 + 1 + 2 * 2


def test_budget_zero_is_refused_before_anything_is_written(run_dir):
    with pytest.raises(ValueError, match="raw policy"):
        run(run_dir, "--budgets", "0", "2")
    assert not (run_dir / "results").exists()


def test_the_raw_policy_is_the_policy_half_of_the_grade(run_dir, late):
    run(run_dir, "--budgets", "1")
    model = net.PolicyValueNet(filters=4, blocks=1)
    model.load_state_dict(torch.load(run_dir / "models" / "t" / "gen_007.pt"))
    assert saved(run_dir)["policy"] == train.evaluate(model, bench.load_bench(run_dir / "positions.tsv"), sims=1)["policy"]


def test_a_missing_generation_fails_before_any_search(run_dir, monkeypatch):
    monkeypatch.setattr(train, "evaluate", lambda *a, **k: (_ for _ in ()).throw(AssertionError("searched")))
    with pytest.raises(FileNotFoundError, match="gen_008.pt"):
        gumbel_check.main(["--name", "t", "--generation", "8", "--root", str(run_dir),
                           "--bench", str(run_dir / "positions.tsv")])
    assert not (run_dir / "results").exists()


def test_every_printed_number_comes_from_the_saved_file(run_dir, capsys):
    run(run_dir, "--budgets", "1", "2")
    data = saved(run_dir)

    def cells(accuracy):
        return " | ".join(f"{accuracy[b]['value'] * 100:.1f} / {accuracy[b]['exact'] * 100:.1f}" if b in accuracy else "-"
                          for b in BANDS)

    expected = [f"| Raw policy | {cells(data['policy'])} | - |"]
    for search, label in (("puct", "PUCT"), ("gumbel", "Gumbel")):
        for budget in ("1", "2"):
            result = data[search][budget]
            expected.append(f"| {label}, {budget} simulations | {cells(result['accuracy'])} | {result['seconds']:.1f} |")
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("|")]
    assert lines[2:] == expected
    assert lines[0] == "| Search | 4–9 | 10–19 | 20–29 | 30+ | Seconds |"
    assert "- | - | - |" in lines[2]
