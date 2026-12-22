from dataclasses import replace

import pytest

from c4zero import train
from experiments import learning_curve, study1
from test_train import small_bench

TINY = train.Config(workers=1, games=2, sims=2, steps=1, batch_size=4, window=2, eval_limit=2, eval_sims=2,
                    filters=4, blocks=1)


class Recorder:
    """Stands in for train.run: fails the first `failures` times, then succeeds."""

    def __init__(self, failures=0, error=OSError("disk full")):
        self.calls, self.failures, self.error = [], failures, error

    def __call__(self, name, generations, config, root):
        self.calls.append((name, generations, config, root))
        if len(self.calls) <= self.failures:
            raise self.error


@pytest.fixture
def fakes(monkeypatch):
    graded, waited = [], []
    monkeypatch.setattr(learning_curve, "main", lambda argv: graded.append(argv))
    return graded, waited


def run(recorder, monkeypatch, fakes, **kwargs):
    graded, waited = fakes
    monkeypatch.setattr(train, "run", recorder)
    study1.run("main", 320, root="r", wait=waited.append, **kwargs)
    return graded, waited


def test_trains_for_the_time_budget_and_then_grades_every_25th_generation(monkeypatch, fakes):
    recorder = Recorder()
    graded, waited = run(recorder, monkeypatch, fakes)
    ((name, generations, config, root),) = recorder.calls
    assert (name, root, config.minutes) == ("main", "r", 320)
    assert generations >= 10_000  # the budget, not a generation count, ends it
    assert config == train.Config(minutes=320)  # the pilot's winner: the defaults
    assert graded == [["--name", "main", "--root", "r", "--bench", train.Config().bench, "--every", "25", "--conversion", "200"]] and waited == []


def test_a_failed_run_is_retried_from_its_checkpoint_after_a_pause(monkeypatch, fakes):
    recorder = Recorder(failures=2)
    graded, waited = run(recorder, monkeypatch, fakes)
    assert len(recorder.calls) == 3 and waited == [study1.PAUSE_SECONDS] * 2 and len(graded) == 1


def test_it_gives_up_after_the_attempts_and_grades_nothing(monkeypatch, fakes):
    recorder = Recorder(failures=99)
    with pytest.raises(OSError, match="disk full"):
        run(recorder, monkeypatch, fakes, attempts=3)
    assert len(recorder.calls) == 3 and fakes[0] == []


def test_every_failed_attempt_prints_where_it_failed(monkeypatch, fakes, capsys):
    run(Recorder(failures=2), monkeypatch, fakes)
    err = capsys.readouterr().err
    assert err.count("Traceback (most recent call last)") == 2 and err.count("OSError: disk full") == 2
    assert "in __call__" in err


def test_an_interrupt_is_not_retried(monkeypatch, fakes):
    recorder = Recorder(failures=1, error=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        run(recorder, monkeypatch, fakes)
    assert len(recorder.calls) == 1


def test_a_whole_run_trains_then_grades_the_checkpoints(tmp_path, monkeypatch):
    path = small_bench(tmp_path / "positions.tsv")
    graded = []
    result = {"calibration": {"mse": {"all": 0.5}}, "conversion": {"search": {"win_kept": 0.5}}}
    monkeypatch.setattr(learning_curve, "grade", lambda model, rows, sims, positions: graded.append(len(rows)) or result)
    study1.run("t", 1e-9, every=100, conversion=2, root=tmp_path, config=replace(TINY, bench=str(path)))
    assert [m.name for m in (tmp_path / "results" / "t" / "eval").iterdir()] == ["gen_000.json"]
    assert graded == [5]
