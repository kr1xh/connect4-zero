import json

import pytest

from c4zero import bench, train
from experiments import learning_curve, pilot
from test_train import small_bench

TINY = dict(workers=1, games=2, sims=2, steps=1, batch_size=4, eval_limit=2, eval_sims=2, filters=4, blocks=1)
CONFIGS = {"base": {}, "wider": {"filters": 6}}


@pytest.fixture(autouse=True)
def few_generations(monkeypatch):
    monkeypatch.setattr(pilot, "NO_LIMIT", 3)  # a lost time budget fails the test instead of running for hours


def run(root):
    path = root / "positions.tsv"
    if not path.exists():
        small_bench(path)
    return pilot.run(root, str(path), minutes=1e-9, configs=CONFIGS, overrides=TINY, grade_sims=2)


def test_each_config_trains_in_its_own_folder_and_is_graded_on_the_whole_benchmark(tmp_path):
    results = run(tmp_path)
    assert [r["name"] for r in results] == ["base", "wider"]
    for result, filters in zip(results, (4, 6)):
        saved = train.load_checkpoint(tmp_path / "models" / f"pilot-{result['name']}" / "checkpoint.pt")
        assert saved["config"]["filters"] == filters and saved["config"]["minutes"] == 1e-9
        assert result["generations"] == 1 and result["games"] == 2 and result["train_seconds"] > 0
        rows = bench.load_bench(tmp_path / "positions.tsv")
        assert sum(b["n"] for b in result["accuracy"]["search"].values()) == len(rows) > 2 * TINY["eval_limit"]
        assert result["calibration"]["mse"]["all"] >= 0
    on_disk = json.loads((tmp_path / "results" / "pilot" / "wider.json").read_text(encoding="utf-8"))
    assert on_disk == results[1]


def test_a_finished_config_is_not_trained_again(tmp_path, monkeypatch):
    first = run(tmp_path)
    (tmp_path / "results" / "pilot" / "wider.json").unlink()
    trained = []
    real = train.run
    monkeypatch.setattr(train, "run", lambda name, *a, **k: trained.append(name) or real(name, *a, **k))
    again = run(tmp_path)
    assert trained == ["pilot-wider"]
    assert again[0] == first[0] and again[1]["generations"] == 1


def test_the_table_shows_the_primary_metric(tmp_path):
    results = run(tmp_path)
    results[0]["accuracy"]["search"] = {"4-9": {"value": 0.8}, "10-19": {"value": 0.9}}
    line = next(row for row in pilot.table(results).splitlines() if row.startswith("| base"))
    assert "85.0" in line and "80.0" in line and "90.0" in line


def test_the_last_net_is_the_one_graded(tmp_path, monkeypatch):
    path = str(small_bench(tmp_path / "positions.tsv"))
    train.run("pilot-base", 2, train.Config(bench=path, **TINY), tmp_path)
    loaded = []
    load = learning_curve.load_model
    monkeypatch.setattr(learning_curve, "load_model", lambda models, weights: loaded.append(weights.name) or load(models, weights))
    assert pilot.grade(tmp_path, "base", path, sims=2)["generations"] == 2
    assert loaded == ["gen_001.pt"]
