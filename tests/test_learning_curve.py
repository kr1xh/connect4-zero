import hashlib
import json
from pathlib import Path


import numpy as np
import pytest
import torch

from c4zero import bench, net, train
from c4zero.game import WIDTH, Position
from experiments import learning_curve
from test_bench_metrics import late_rows


def outcome_rows():
    """Two won, one drawn and one lost position, across two ply bands (scores are made up)."""
    lost = [-1, -2, -1, -2, -1, -2, -1]
    return [bench.Row("4444", 4, [1, 0, -1, 1, -1, 0, -1], False, False),
            bench.Row("443322", 6, [0, -1, -1, 0, -1, -1, 0], False, False),
            bench.Row("111111222222", 12, [None, None, 2, 1, -1, 0, -1], False, False),
            bench.Row("121212343434", 12, lost, False, False)]


TRUTH = {Position.from_moves(r.moves).key(): v for r, v in zip(outcome_rows(), (1.0, 0.0, 1.0, -1.0))}


def evaluator_saying(value_of):
    def evaluate(positions):
        return np.full((len(positions), WIDTH), 1 / WIDTH), np.array([value_of(p) for p in positions])
    return evaluate


def test_a_value_head_that_knows_the_outcome_has_no_error_and_sits_on_the_diagonal():
    result = bench.calibration(evaluator_saying(lambda p: TRUTH[p.key()]), outcome_rows())
    assert result["mse"] == {"4-9": 0.0, "10-19": 0.0, "all": 0.0}
    filled = [(b["lo"], b["n"], b["predicted"], b["outcome"]) for b in result["bins"] if b["n"]]
    assert filled == [(-1.0, 1, -1.0, -1.0), (0.0, 1, 0.0, 0.0), (pytest.approx(0.8), 2, 1.0, 1.0)]


def test_calibration_error_is_the_mean_squared_distance_to_the_outcome():
    assert bench.calibration(evaluator_saying(lambda p: 0.0), outcome_rows())["mse"] == {
        "4-9": 0.5, "10-19": 1.0, "all": 0.75}
    flipped = bench.calibration(evaluator_saying(lambda p: -TRUTH[p.key()]), outcome_rows())
    assert flipped["mse"]["all"] == 3.0


def test_calibration_bins_cover_minus_one_to_one_and_call_the_evaluator_once():
    calls = []

    def evaluator(positions):
        calls.append(len(positions))
        return np.zeros((len(positions), WIDTH)), np.array([-1.0, -0.05, 0.05, 1.0])

    result = bench.calibration(evaluator, outcome_rows(), bins=4)
    assert calls == [4]
    assert [(b["lo"], b["hi"], b["n"]) for b in result["bins"]] == [
        (-1.0, -0.5, 1), (-0.5, 0.0, 1), (0.0, 0.5, 1), (0.5, 1.0, 1)]
    assert result["bins"][1]["predicted"] == pytest.approx(-0.05) and result["bins"][1]["outcome"] == 0.0


@pytest.fixture(scope="module")
def late():
    return late_rows(4, 3)


@pytest.fixture
def run_dir(tmp_path, late):
    """A trained-run folder with a net of a non-default shape and three generations of weights."""
    path = tmp_path / "positions.tsv"
    bench.append_rows(path, late)
    models = tmp_path / "models" / "t"
    models.mkdir(parents=True)
    torch.manual_seed(0)
    model = net.PolicyValueNet(filters=4, blocks=1)
    for generation in range(4):
        torch.save(model.state_dict(), models / f"gen_{generation:03d}.pt")
    train.save_checkpoint(models / "checkpoint.pt", {"config": {"filters": 4, "blocks": 1}})
    return tmp_path


def run(root, *extra):
    learning_curve.main(["--name", "t", "--root", str(root), "--bench", str(root / "positions.tsv"),
                         "--sims", "3", "--conversion", "2", *extra])


def evaluated(root):
    return sorted(p.name for p in (root / "results" / "t" / "eval").iterdir())


def test_grades_every_checkpoint_with_the_net_shape_the_run_recorded(run_dir, late):
    run(run_dir)
    assert evaluated(run_dir) == [f"gen_00{g}.json" for g in range(4)]
    result = json.loads((run_dir / "results" / "t" / "eval" / "gen_002.json").read_text(encoding="utf-8"))
    assert (result["generation"], result["sims"], result["conversion_positions"]) == (2, 3, 2)
    assert set(result["accuracy"]) == {"policy", "search"}
    assert result["calibration"]["mse"]["all"] >= 0
    for agent in ("policy", "search"):
        assert (result["conversion"][agent]["n_win"], result["conversion"][agent]["n_draw"]) == (2, 2)


def test_every_k_grades_each_kth_generation_and_the_last(run_dir):
    run(run_dir, "--every", "2")
    assert evaluated(run_dir) == ["gen_000.json", "gen_002.json", "gen_003.json"]


def test_a_finished_checkpoint_is_not_graded_again(run_dir, monkeypatch):
    run(run_dir)
    (run_dir / "results" / "t" / "eval" / "gen_001.json").unlink()
    graded = []
    grade = learning_curve.grade
    monkeypatch.setattr(learning_curve, "grade", lambda *a, **k: graded.append(1) or grade(*a, **k))
    run(run_dir)
    assert len(graded) == 1


def test_results_made_with_other_settings_are_not_silently_mixed(run_dir):
    run(run_dir)
    with pytest.raises(ValueError, match="gen_000.json"):
        run(run_dir, "--sims", "5")


def graded_file(root, generation=0):
    return root / "results" / "t" / "eval" / f"gen_{generation:03d}.json"


def test_a_grade_records_the_benchmark_the_weights_and_the_seed_it_used(run_dir, late):
    run(run_dir)
    result = json.loads(graded_file(run_dir, 1).read_text(encoding="utf-8"))
    assert result["bench_rows"] == len(late) and result["seed"] == learning_curve.SEED
    assert result["bench_sha256"] == hashlib.sha256((run_dir / "positions.tsv").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert result["weights_sha256"] == hashlib.sha256((run_dir / "models" / "t" / "gen_001.pt").read_bytes()).hexdigest()


def test_grades_of_another_benchmark_are_not_silently_mixed(run_dir):
    run(run_dir)
    bench.append_rows(run_dir / "positions.tsv", [bench.Row("1212123", 7, [3, 1, 0, 2, 1, 0, 1], False, False)])
    with pytest.raises(ValueError, match="gen_000.json.*bench"):
        run(run_dir)


def test_grades_of_other_weights_are_not_silently_mixed(run_dir):
    run(run_dir)
    torch.manual_seed(5)
    torch.save(net.PolicyValueNet(filters=4, blocks=1).state_dict(), run_dir / "models" / "t" / "gen_002.pt")
    with pytest.raises(ValueError, match="gen_002.json.*weights"):
        run(run_dir)


def test_grades_from_before_these_fields_existed_are_kept(run_dir, monkeypatch):
    run(run_dir)
    for generation in range(4):
        path = graded_file(run_dir, generation)
        result = json.loads(path.read_text(encoding="utf-8"))
        for key in ("bench_rows", "bench_sha256", "seed", "weights_sha256"):
            del result[key]
        path.write_text(json.dumps(result), encoding="utf-8")
    graded = []
    monkeypatch.setattr(learning_curve, "grade", lambda *a, **k: graded.append(1))
    run(run_dir)
    assert graded == []


def test_conversion_plays_the_same_positions_as_the_baselines(run_dir, monkeypatch):
    starts = []
    play_out = bench._play_out
    monkeypatch.setattr(bench, "_play_out", lambda agent, pos: starts.append(pos.key()) or play_out(agent, pos))
    bench.evaluate("heuristic", run_dir / "positions.tsv", run_dir / "h.json", n_conversion=2)
    baseline, starts[:] = list(starts), []
    run(run_dir, "--every", "100")  # generations 0 and the last
    assert starts == baseline * 4  # raw policy and search, for each of the two checkpoints


def test_the_policy_agent_follows_the_priors_and_the_search_agent_searches(run_dir, monkeypatch):
    pos = Position.from_moves("121212")  # column 0 wins at once

    def prefers_last(positions):
        priors = np.tile(np.arange(WIDTH) / 21, (len(positions), 1))
        return priors, np.zeros(len(positions))

    assert learning_curve.policy_agent(prefers_last)(pos) == WIDTH - 1
    agents = []
    conversion = bench.conversion
    monkeypatch.setattr(bench, "conversion", lambda agent, *a: agents.append(agent) or conversion(agent, *a))
    searched = []
    run_mcts = bench.run_mcts
    monkeypatch.setattr(bench, "run_mcts", lambda *a, **k: searched.append(1) or run_mcts(*a, **k))
    run(run_dir, "--every", "100")
    assert len(agents) == 4 and searched
    before = len(searched)
    agents[0](pos)
    assert len(searched) == before  # the first conversion of a checkpoint is the raw policy
    agents[1](pos)
    assert len(searched) == before + 1


def test_a_failed_write_leaves_nothing_that_counts_as_graded(run_dir, monkeypatch):
    write_text = Path.write_text

    def half_a_file(self, text, **kwargs):
        if self.name.startswith("gen_"):
            write_text(self, text[:10], **kwargs)
            raise OSError("disk full")
        return write_text(self, text, **kwargs)

    monkeypatch.setattr(Path, "write_text", half_a_file)
    with pytest.raises(OSError):
        run(run_dir)
    monkeypatch.setattr(Path, "write_text", write_text)
    run(run_dir)
    assert json.loads((run_dir / "results" / "t" / "eval" / "gen_000.json").read_text(encoding="utf-8"))["sims"] == 3


def test_load_model_brings_back_the_saved_weights(run_dir):
    models = run_dir / "models" / "t"
    saved = torch.load(models / "gen_003.pt")
    torch.manual_seed(1)
    model = learning_curve.load_model(models, models / "gen_003.pt")
    for key, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, saved[key])


def test_conversion_leaves_out_the_opening_band(monkeypatch):
    plies = []
    monkeypatch.setattr(bench, "conversion", lambda agent, rows, *a: plies.extend(r.ply for r in rows))
    learning_curve.grade(net.PolicyValueNet(filters=4, blocks=1), outcome_rows(), sims=2, positions=2)
    assert plies and min(plies) >= bench.CONVERSION_MIN_PLY


def test_named_generations_are_graded_into_their_own_folder_and_leave_the_default_results_alone(run_dir):
    run(run_dir)
    before = (run_dir / "results" / "t" / "eval" / "gen_003.json").read_text(encoding="utf-8")
    run(run_dir, "--generations", "1", "3", "--every", "2", "--out", "eval-more", "--sims", "5")
    assert evaluated(run_dir) == [f"gen_00{g}.json" for g in range(4)]
    assert sorted(p.name for p in (run_dir / "results" / "t" / "eval-more").iterdir()) == ["gen_001.json", "gen_003.json"]
    assert (run_dir / "results" / "t" / "eval" / "gen_003.json").read_text(encoding="utf-8") == before
    assert json.loads((run_dir / "results" / "t" / "eval-more" / "gen_003.json").read_text(encoding="utf-8"))["sims"] == 5


def test_a_named_generation_that_was_not_saved_is_an_error(run_dir):
    with pytest.raises(FileNotFoundError, match="gen_007"):
        run(run_dir, "--generations", "7")


def test_a_missing_generation_in_the_list_stops_before_anything_is_graded(run_dir):
    with pytest.raises(FileNotFoundError, match="gen_007"):
        run(run_dir, "--generations", "1", "7", "--out", "eval-more")
    assert not (run_dir / "results" / "t" / "eval-more").exists()


def test_zero_conversion_positions_skips_the_playouts(run_dir):
    run(run_dir, "--generations", "1", "--conversion", "0", "--out", "eval-no-play")
    result = json.loads((run_dir / "results" / "t" / "eval-no-play" / "gen_001.json").read_text(encoding="utf-8"))
    assert result["conversion_positions"] == 0
    for agent in ("policy", "search"):
        assert (result["conversion"][agent]["n_win"], result["conversion"][agent]["n_draw"]) == (0, 0)
    assert all(band["n"] > 0 for band in result["accuracy"]["search"].values())  # accuracy is still graded
