import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from c4zero import bench, net, selfplay, train
from c4zero.game import WIDTH, Position

TINY = train.Config(workers=1, games=4, sims=4, steps=2, batch_size=8, window=2, eval_limit=3, eval_sims=4,
                    filters=4, blocks=1)


def small_bench(path):
    moves = ["4444", "443322", "121212343434", "111111222222", "4455"]
    assert not any(Position.from_moves(m).is_terminal() for m in moves)
    bench.append_rows(path, [bench.Row(m, len(m), [1, 0, -1, 1, -1, 0, -1], False, False) for m in moves])
    return path


@pytest.fixture
def config(tmp_path):
    return replace(TINY, bench=str(small_bench(tmp_path / "positions.tsv")))


def metrics(root, name="t"):
    return [json.loads(line) for line in (root / "results" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


def checkpoint(root, name="t"):
    return train.load_checkpoint(root / "models" / name / "checkpoint.pt")


def example_data(n: int, fill: float = 0.0) -> selfplay.SelfPlayData:
    planes = np.full((n, 2, 6, 7), fill, dtype=np.float32)
    policy = np.full((n, WIDTH), 1 / WIDTH, dtype=np.float32)
    return selfplay.SelfPlayData(planes, policy, np.full(n, fill, dtype=np.float32), [])


def test_train_step_teaches_the_policy_column_and_the_value_sign():
    torch.manual_seed(0)
    model = net.PolicyValueNet(filters=8, blocks=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    planes = np.stack([Position.from_moves(m).to_planes() for m in ("", "4", "44", "445")])
    policy = np.zeros((4, WIDTH), dtype=np.float32)
    policy[:, 2] = 1
    value = np.ones(4, dtype=np.float32)
    first = train.train_step(model, optimizer, planes, policy, value)
    for _ in range(60):
        last = train.train_step(model, optimizer, planes, policy, value)
    assert last[0] < first[0] and last[1] < first[1] and model.training
    priors, values = net.NetEvaluator(model)([Position(), Position.from_moves("4")])
    assert (priors.argmax(axis=1) == 2).all() and (values > 0.5).all()


def test_buffer_keeps_only_the_newest_generations():
    buffer = train.ReplayBuffer(window=2)
    for fill in (1.0, 2.0, 3.0):
        buffer.add(example_data(3, fill))
    assert len(buffer) == 6
    _, _, value = buffer.sample(200, np.random.default_rng(0))
    assert set(value.tolist()) == {2.0, 3.0}


def test_sampling_mirrors_about_half_the_examples_planes_and_policy_together():
    pos = Position.from_moves("112")
    policy = np.arange(WIDTH, dtype=np.float32) / 21
    buffer = train.ReplayBuffer(window=1)
    buffer.add(selfplay.SelfPlayData(pos.to_planes()[None], policy[None], np.zeros(1, dtype=np.float32), []))
    planes, targets, _ = buffer.sample(200, np.random.default_rng(0))
    mirrored = [np.array_equal(p, pos.mirror().to_planes()) for p in planes]
    assert 60 < sum(mirrored) < 140
    for flipped, p, target in zip(mirrored, planes, targets):
        np.testing.assert_array_equal(p, (pos.mirror() if flipped else pos).to_planes())
        np.testing.assert_array_equal(target, policy[::-1] if flipped else policy)


def test_batched_evaluation_matches_grading_position_by_position(tmp_path):
    torch.manual_seed(1)
    model = net.PolicyValueNet(filters=4, blocks=1).train()
    rows = bench.load_bench(small_bench(tmp_path / "positions.tsv"))
    result = train.evaluate(model, rows, sims=20)
    evaluator = net.NetEvaluator(model)

    def raw(pos):
        priors = evaluator([pos])[0][0]
        return max(pos.legal_moves(), key=lambda c: priors[c])

    assert result["policy"] == bench.accuracy(raw, rows)
    assert result["search"] == bench.accuracy(bench.mcts_agent(evaluator, 20, seed=0), rows)
    assert model.training  # evaluation leaves the mode as it found it


def test_a_run_writes_weights_checkpoint_and_one_metrics_line_per_generation(tmp_path, config):
    train.run("t", 2, config, root=tmp_path)
    lines = metrics(tmp_path)
    assert [m["generation"] for m in lines] == [0, 1]
    assert lines[1]["games"] == 2 * config.games and lines[1]["positions"] > lines[0]["positions"]
    assert lines[1]["train_seconds"] > lines[0]["train_seconds"] > 0
    assert set(lines[0]["accuracy"]) == {"policy", "search"}
    models = tmp_path / "models" / "t"
    for name in ("gen_000.pt", "gen_001.pt"):
        net.PolicyValueNet(filters=4, blocks=1).load_state_dict(torch.load(models / name))
    saved = checkpoint(tmp_path)
    assert saved["counters"]["generation"] == 2
    for key, tensor in torch.load(models / "gen_001.pt").items():
        torch.testing.assert_close(tensor, saved["model"][key])


def test_running_again_continues_where_it_stopped(tmp_path, config, monkeypatch):
    seeds = []
    play = selfplay.SelfPlayPool.play

    def spy(self, model, n_games, n_sims, seed, **options):
        seeds.append(seed)
        return play(self, model, n_games, n_sims, seed, **options)

    monkeypatch.setattr(selfplay.SelfPlayPool, "play", spy)
    train.run("t", 2, config, root=tmp_path)
    before = checkpoint(tmp_path)
    train.run("t", 3, config, root=tmp_path)
    after = checkpoint(tmp_path)
    assert [m["generation"] for m in metrics(tmp_path)] == [0, 1, 2]
    assert after["counters"]["games"] == 3 * config.games
    assert len(set(seeds)) == 3 == len(seeds)  # a new seed each generation, nothing replayed
    # the buffer carried over: the window of 2 holds generation 1 as it was saved, then generation 2
    np.testing.assert_array_equal(after["buffer"][0][0], before["buffer"][1][0])
    steps = [state["step"] for state in after["optimizer"]["state"].values()]
    assert steps and all(int(s) == 3 * config.steps for s in steps)


@pytest.mark.parametrize("where", ["evaluate", "save_checkpoint"])
def test_a_crash_in_a_generation_leaves_no_duplicate_and_no_gap(tmp_path, config, monkeypatch, where):
    real = getattr(train, where)
    calls = []

    def crash_second_time(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt("killed")
        return real(*args, **kwargs)

    monkeypatch.setattr(train, where, crash_second_time)
    with pytest.raises(KeyboardInterrupt):
        train.run("t", 3, config, root=tmp_path)
    assert checkpoint(tmp_path)["counters"]["generation"] == 1
    monkeypatch.setattr(train, where, real)
    train.run("t", 3, config, root=tmp_path)
    lines = metrics(tmp_path)
    assert [m["generation"] for m in lines] == [0, 1, 2]
    assert [m["games"] for m in lines] == [4, 8, 12]


def test_a_half_written_metrics_line_is_dropped_on_resume(tmp_path, config):
    train.run("t", 1, config, root=tmp_path)
    with (tmp_path / "results" / "t.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"generation": 1, "games"')
    train.run("t", 2, config, root=tmp_path)
    assert [m["generation"] for m in metrics(tmp_path)] == [0, 1]


def test_a_failed_checkpoint_write_leaves_the_previous_one_readable(tmp_path, config, monkeypatch):
    train.run("t", 1, config, root=tmp_path)
    real_save = torch.save

    def half_a_file(obj, path, *args, **kwargs):
        if Path(path).name.startswith("checkpoint"):  # not the whole path: tmp_path holds the test's name
            with open(path, "wb") as f:
                f.write(b"half")
            raise OSError("disk full")
        return real_save(obj, path, *args, **kwargs)

    monkeypatch.setattr(torch, "save", half_a_file)
    with pytest.raises(OSError):
        train.run("t", 2, config, root=tmp_path)
    assert checkpoint(tmp_path)["counters"]["generation"] == 1
    monkeypatch.setattr(torch, "save", real_save)
    train.run("t", 2, config, root=tmp_path)
    assert checkpoint(tmp_path)["counters"]["generation"] == 2


def test_command_line_runs_and_resumes(tmp_path, config):
    args = ["--name", "cli", "--root", str(tmp_path), "--bench", config.bench, "--workers", "1", "--games", "2",
            "--sims", "2", "--steps", "1", "--batch-size", "4", "--eval-limit", "2", "--eval-sims", "2",
            "--filters", "4", "--blocks", "1"]
    train.main(args + ["--generations", "1"])
    train.main(args + ["--generations", "2"])
    assert [m["generation"] for m in metrics(tmp_path, "cli")] == [0, 1]


def test_resume_restores_the_sampling_generator_and_applies_new_optimizer_options(tmp_path, config, monkeypatch):
    train.run("t", 1, config, root=tmp_path)
    saved = checkpoint(tmp_path)
    states = []
    sample = train.ReplayBuffer.sample

    def spy(self, batch_size, rng):
        states.append(rng.bit_generator.state)
        return sample(self, batch_size, rng)

    monkeypatch.setattr(train.ReplayBuffer, "sample", spy)
    train.run("t", 2, replace(config, lr=0.5, weight_decay=0.25), root=tmp_path)
    assert states[0] == saved["rng"]
    group = checkpoint(tmp_path)["optimizer"]["param_groups"][0]
    assert (group["lr"], group["weight_decay"]) == (0.5, 0.25)


def test_the_metrics_line_is_on_disk_before_the_checkpoint_that_counts_it(tmp_path, config, monkeypatch):
    save = train.save_checkpoint

    def check_then_save(path, state):
        assert [m["generation"] for m in metrics(tmp_path)] == list(range(state["counters"]["generation"]))
        save(path, state)

    monkeypatch.setattr(train, "save_checkpoint", check_then_save)
    train.run("t", 2, config, root=tmp_path)


def test_raw_policy_accuracy_follows_the_net_priors(tmp_path):
    model = net.PolicyValueNet(filters=4, blocks=1)
    rows = bench.load_bench(small_bench(tmp_path / "positions.tsv"))
    for column, share in ((0, 1.0), (6, 0.0)):  # column 0 wins in every stub row, column 6 loses
        with torch.no_grad():
            model.policy_head[-1].weight.zero_()
            model.policy_head[-1].bias.zero_()
            model.policy_head[-1].bias[column] = 20.0
        # the one row whose column 0 is full chooses another column, so it is left out
        open_rows = [r for r in rows if Position.from_moves(r.moves).can_play(column)]
        result = train.evaluate(model, open_rows, sims=1)["policy"]
        assert {band["value"] for band in result.values()} == {share}


def test_resume_plays_with_the_saved_weights(tmp_path, config, monkeypatch):
    train.run("t", 1, config, root=tmp_path)
    saved = checkpoint(tmp_path)["model"]
    seen = []
    play = selfplay.SelfPlayPool.play

    def spy(self, model, *args, **kwargs):
        seen.append({k: v.clone() for k, v in model.state_dict().items()})
        return play(self, model, *args, **kwargs)

    monkeypatch.setattr(selfplay.SelfPlayPool, "play", spy)
    train.run("t", 2, config, root=tmp_path)
    for key, tensor in saved.items():
        torch.testing.assert_close(seen[0][key], tensor)


def test_a_time_budget_stops_the_run_and_a_rerun_adds_nothing(tmp_path, config):
    short = replace(config, minutes=1e-9)  # spent as soon as one generation is done
    train.run("t", 5, short, root=tmp_path)
    assert [m["generation"] for m in metrics(tmp_path)] == [0]
    train.run("t", 5, short, root=tmp_path)
    assert [m["generation"] for m in metrics(tmp_path)] == [0]
    train.run("t", 2, config, root=tmp_path)  # no budget: runs on to the generation asked for
    assert [m["generation"] for m in metrics(tmp_path)] == [0, 1]


def test_the_time_budget_counts_self_play_and_training_across_resumes(tmp_path, config):
    train.run("t", 1, config, root=tmp_path)
    spent = checkpoint(tmp_path)["counters"]
    seconds = spent["selfplay_seconds"] + spent["train_seconds"]
    train.run("t", 3, replace(config, minutes=seconds / 60 / 2), root=tmp_path)  # already over
    assert len(metrics(tmp_path)) == 1
    # twice what has been spent, in minutes: not over yet (read as seconds it would be)
    train.run("t", 2, replace(config, minutes=seconds * 2 / 60), root=tmp_path)
    assert len(metrics(tmp_path)) == 2


def test_evaluation_in_chunks_gives_the_same_answer_with_one_search_per_chunk(tmp_path, monkeypatch):
    torch.manual_seed(2)
    model = net.PolicyValueNet(filters=4, blocks=1)
    rows = bench.load_bench(small_bench(tmp_path / "positions.tsv"))
    roots = []
    run_mcts = train.run_mcts
    monkeypatch.setattr(train, "run_mcts", lambda positions, *a, **k: roots.append(len(positions)) or run_mcts(positions, *a, **k))
    whole = train.evaluate(model, rows, sims=6, chunk=100)
    assert roots == [5]
    roots.clear()
    assert train.evaluate(model, rows, sims=6, chunk=2) == whole
    assert roots == [2, 2, 1]


def test_gumbel_grading_has_the_same_shape_and_leaves_the_policy_half_alone(tmp_path):
    torch.manual_seed(3)
    model = net.PolicyValueNet(filters=4, blocks=1)
    rows = bench.load_bench(small_bench(tmp_path / "positions.tsv"))
    plain, gumbel = train.evaluate(model, rows, sims=6), train.evaluate(model, rows, sims=6, search="gumbel")
    assert gumbel.keys() == plain.keys() == {"policy", "search"}
    assert gumbel["search"].keys() == plain["search"].keys() and len(plain["search"]) >= 2  # one entry per band
    assert {b["n"] for b in gumbel["search"].values()} == {b["n"] for b in plain["search"].values()}
    assert gumbel["policy"] == plain["policy"]


def test_gumbel_grading_gives_the_same_answer_in_chunks_of_any_size(tmp_path):
    torch.manual_seed(4)
    model = net.PolicyValueNet(filters=4, blocks=1)
    rows = bench.load_bench(small_bench(tmp_path / "positions.tsv"))
    whole = train.evaluate(model, rows, sims=6, chunk=500, search="gumbel")
    assert train.evaluate(model, rows, sims=6, chunk=1, search="gumbel") == whole


def test_grading_with_an_unknown_search_is_refused(tmp_path):
    rows = bench.load_bench(small_bench(tmp_path / "positions.tsv"))
    with pytest.raises(ValueError, match="search"):
        train.evaluate(net.PolicyValueNet(filters=4, blocks=1), rows, sims=2, search="alphabeta")


def test_gumbel_grading_adds_no_noise_unless_asked(tmp_path, monkeypatch):
    model = net.PolicyValueNet(filters=4, blocks=1)
    rows = bench.load_bench(small_bench(tmp_path / "positions.tsv"))
    seen = []
    run_gumbel = train.run_gumbel
    monkeypatch.setattr(train, "run_gumbel", lambda *a, **k: seen.append(k) or run_gumbel(*a, **k))
    train.evaluate(model, rows, sims=2, search="gumbel")
    train.evaluate(model, rows, sims=2, search="gumbel", gumbel={"gumbel_scale": 1.0, "max_considered": 3})
    assert [k["gumbel_scale"] for k in seen] == [0.0, 1.0] and seen[1]["max_considered"] == 3


def test_the_configured_search_plays_the_games(tmp_path, config, monkeypatch):
    seen = []
    play = selfplay.SelfPlayPool.play
    monkeypatch.setattr(selfplay.SelfPlayPool, "play",
                        lambda self, *a, **kw: seen.append(kw.get("search")) or play(self, *a, **kw))
    train.run("t", 1, config, root=tmp_path)
    train.run("g", 2, replace(config, search="gumbel"), root=tmp_path)
    assert seen == ["puct", "gumbel", "gumbel"]
    assert [m["generation"] for m in metrics(tmp_path, "g")] == [0, 1]
    assert checkpoint(tmp_path, "g")["config"]["search"] == "gumbel"


def test_an_unknown_search_is_refused_before_anything_is_written(tmp_path, config):
    with pytest.raises(ValueError, match="search"):
        train.run("bad", 1, replace(config, search="alphabeta"), root=tmp_path)
    assert not (tmp_path / "models" / "bad").exists()


def test_command_line_takes_the_search(tmp_path, config):
    args = ["--name", "cli", "--root", str(tmp_path), "--bench", config.bench, "--workers", "1", "--games", "2",
            "--sims", "2", "--steps", "1", "--batch-size", "4", "--eval-limit", "2", "--eval-sims", "2",
            "--filters", "4", "--blocks", "1", "--search", "gumbel", "--generations", "1"]
    train.main(args)
    assert checkpoint(tmp_path, "cli")["config"]["search"] == "gumbel"


def test_the_per_generation_grade_stays_puct_whatever_trains_the_net(tmp_path, config, monkeypatch):
    graded = []
    evaluate = train.evaluate
    monkeypatch.setattr(train, "evaluate", lambda *a, **kw: graded.append(kw.get("search", "puct")) or evaluate(*a, **kw))
    train.run("g", 1, replace(config, search="gumbel"), root=tmp_path)
    assert graded == ["puct"]


def test_the_awake_clock_runs_in_seconds_and_follows_real_time():
    import time
    before, wall = train.clock(), time.perf_counter()
    time.sleep(0.3)
    awake, elapsed = train.clock() - before, time.perf_counter() - wall
    assert 0.25 < awake < 0.6 and abs(awake - elapsed) < 0.1


def test_the_time_counters_and_the_budget_read_the_awake_clock(tmp_path, config, monkeypatch):
    ticks = iter(range(0, 10_000, 100))  # every reading of the clock is 100 s after the last
    monkeypatch.setattr(train, "clock", lambda: next(ticks))
    train.run("t", 3, replace(config, minutes=4.0), root=tmp_path)  # 240 s: 200 s after one generation, so two run
    counters = checkpoint(tmp_path)["counters"]
    assert counters["generation"] == 2 and counters["selfplay_seconds"] == 200 and counters["train_seconds"] == 200


def test_a_checkpoint_cannot_run_code_when_it_is_loaded(tmp_path):
    marker = tmp_path / "ran"

    class Payload:
        def __reduce__(self):
            return Path.write_text, (marker, "the pickle ran")

    path = tmp_path / "checkpoint.pt"
    torch.save({"model": Payload()}, path)
    with pytest.raises(Exception):
        train.load_checkpoint(path)
    assert not marker.exists()


def test_a_checkpoint_with_arrays_and_a_generator_state_loads_back_unchanged(tmp_path):
    state = {"buffer": [(np.arange(6, dtype=np.int8).reshape(2, 3), np.ones((2, 7), np.float32), np.array([1.0, -1.0], np.float32))],
             "rng": np.random.default_rng(3).bit_generator.state, "counters": {"generation": 2, "games": 8, "selfplay_seconds": 1.5},
             "config": {"sims": 4, "search": "puct"}, "model": net.PolicyValueNet(filters=4, blocks=1).state_dict()}
    train.save_checkpoint(tmp_path / "checkpoint.pt", state)
    back = train.load_checkpoint(tmp_path / "checkpoint.pt")
    assert back["rng"] == state["rng"] and back["counters"] == state["counters"] and back["config"] == state["config"]
    for got, want in zip(back["buffer"][0], state["buffer"][0]):
        assert np.array_equal(got, want) and got.dtype == want.dtype
    assert all(torch.equal(back["model"][k], v) for k, v in state["model"].items())


def test_a_non_finite_loss_stops_the_run_before_the_generation_is_saved(tmp_path, config, monkeypatch):
    train.run("t", 1, config, root=tmp_path)
    monkeypatch.setattr(train, "train_step", lambda *a, **k: np.array([float("nan"), 0.5]))
    with pytest.raises(FloatingPointError, match="generation 1"):
        train.run("t", 2, config, root=tmp_path)
    assert [m["generation"] for m in metrics(tmp_path)] == [0]
    assert checkpoint(tmp_path)["counters"]["generation"] == 1


def test_a_garbled_line_inside_the_metrics_file_is_refused_not_dropped(tmp_path, config):
    train.run("t", 2, config, root=tmp_path)
    path = tmp_path / "results" / "t.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text(lines[0][:-5] + "\n" + lines[1] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        train.run("t", 3, config, root=tmp_path)


def test_resuming_with_other_run_options_warns_and_names_them(tmp_path, config, capsys):
    train.run("t", 1, config, root=tmp_path)
    capsys.readouterr()
    train.run("t", 2, replace(config, sims=config.sims + 2, window=config.window + 1), root=tmp_path)
    err = capsys.readouterr().err
    assert "sims" in err and "window" in err and "lr" not in err


def test_resuming_with_only_the_optimizer_or_the_budget_changed_is_quiet(tmp_path, config, capsys):
    train.run("t", 1, config, root=tmp_path)
    capsys.readouterr()
    train.run("t", 2, replace(config, lr=config.lr / 2, weight_decay=0.0, minutes=500.0), root=tmp_path)
    assert capsys.readouterr().err == ""
