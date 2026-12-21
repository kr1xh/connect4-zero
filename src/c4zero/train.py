"""The generation loop: play games with the current net, train on the newest ones, grade, checkpoint.

    python -m c4zero.train --name main --generations 100

--generations is the total to reach; --minutes also stops once self-play and training have taken
that long in all. Running the same name again resumes from its checkpoint, so pass the same options. Files: models/<name>/gen_NNN.pt (weights after each generation),
models/<name>/checkpoint.pt (everything needed to resume) and results/<name>.jsonl (one line per
generation).
"""
from __future__ import annotations

import argparse
import codecs
import json
import ctypes
import os
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from c4zero import bench, selfplay
from c4zero.game import Position
from c4zero.gumbel import run_gumbel
from c4zero.mcts import run_mcts, select_move
from c4zero.net import BLOCKS, FILTERS, NetEvaluator, PolicyValueNet


def clock() -> float:
    """Seconds the machine has been awake. time.perf_counter also counts sleep, which would end a timed run early."""
    if sys.platform == "win32":
        ticks = ctypes.c_ulonglong()
        ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(ticks))
        return ticks.value / 1e7
    return time.monotonic()  # shortcut: CLOCK_MONOTONIC skips suspend on Linux only; fine until a Mac runs this


@dataclass(frozen=True)
class Config:
    workers: int = 3
    games: int = 192          # per generation
    sims: int = 50
    search: str = "puct"     # self-play search: puct or gumbel
    steps: int = 100          # training steps per generation
    batch_size: int = 256
    window: int = 5           # generations kept in the replay buffer
    lr: float = 1e-3
    weight_decay: float = 1e-4
    eval_limit: int = 100     # benchmark rows per ply band
    eval_sims: int = 50
    filters: int = FILTERS
    blocks: int = BLOCKS
    bench: str = bench.DEFAULT_PATH
    seed: int = 0
    minutes: float = 0.0      # no new generation after this much self-play and training; 0 is no limit


class ReplayBuffer:
    """The examples of the last `window` generations, oldest first."""

    def __init__(self, window: int) -> None:
        self.generations: deque[tuple[np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=window)

    def add(self, data: selfplay.SelfPlayData) -> None:
        self.generations.append((data.planes, data.policy, data.value))

    def __len__(self) -> int:
        return sum(len(value) for _, _, value in self.generations)

    def sample(self, batch_size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Examples drawn with replacement, each mirrored with probability 1/2."""
        planes, policy, value = (np.concatenate(parts) for parts in zip(*self.generations))
        index = rng.integers(len(value), size=batch_size)
        planes, policy, value = planes[index], policy[index], value[index]
        flip = rng.random(batch_size) < 0.5
        planes[flip], policy[flip] = selfplay.mirror(planes[flip], policy[flip])
        return planes, policy, value


def train_step(model: PolicyValueNet, optimizer: torch.optim.Optimizer, planes: np.ndarray, policy: np.ndarray,
               value: np.ndarray) -> tuple[float, float]:
    """One optimizer step. Returns the policy loss (cross-entropy to the policy target) and the value loss."""
    model.train()
    logits, predicted = model(torch.from_numpy(planes))
    policy_loss = -(torch.from_numpy(policy) * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
    value_loss = F.mse_loss(predicted, torch.from_numpy(value))
    optimizer.zero_grad()
    (policy_loss + value_loss).backward()
    optimizer.step()
    return policy_loss.item(), value_loss.item()


def evaluate(model: PolicyValueNet, rows: list[bench.Row], sims: int, chunk: int = 500, search: str = "puct",
             gumbel: dict | None = None) -> dict:
    """Benchmark accuracy of the raw policy and of the search, `chunk` positions searched in one batch.

    The trees of a batch are held in memory together, so a search of 1,000 simulations needs a smaller chunk.
    `search="gumbel"` grades `run_gumbel` instead, without root noise unless `gumbel` sets `gumbel_scale`.
    """
    if search not in ("puct", "gumbel"):
        raise ValueError(f"unknown search {search!r}")
    positions = [Position.from_moves(row.moves) for row in rows]
    evaluator = NetEvaluator(model)
    rng = np.random.default_rng(0)  # only drawn from when gumbel_scale > 0, and shared across chunks
    policy, chosen = {}, {}
    for start in range(0, len(positions), chunk):
        batch = positions[start:start + chunk]
        priors, _ = evaluator(batch)
        policy.update({p.key(): max(p.legal_moves(), key=row.__getitem__) for p, row in zip(batch, priors)})
        if search == "gumbel":
            actions, _ = run_gumbel(batch, evaluator, sims, rng=rng, **{"gumbel_scale": 0.0, **(gumbel or {})})
            chosen.update({p.key(): int(a) for p, a in zip(batch, actions)})
        else:
            visits = run_mcts(batch, evaluator, sims, rng=rng)
            chosen.update({p.key(): select_move(v, 0, rng) for p, v in zip(batch, visits)})
    return {name: bench.accuracy(lambda p, c=choice: c[p.key()], rows)
            for name, choice in (("policy", policy), ("search", chosen))}


def _replace(path: Path, write) -> None:
    """Write next to the file, then swap it in: a kill leaves either the old file or the new one."""
    temporary = path.with_name(path.name + ".tmp")
    write(temporary)
    os.replace(temporary, path)


def save_checkpoint(path: Path, state: dict) -> None:
    _replace(path, lambda temporary: torch.save(state, temporary))


def _numpy_globals() -> list:
    """The numpy parts a saved buffer and generator state unpickle through, and nothing else."""
    core = getattr(np, "_core", None) or np.core  # numpy 2 renamed core to _core
    kinds = [getattr(np.dtypes, name) for name in dir(np.dtypes) if name.endswith("DType")]  # newer numpy pickles dtype classes
    return [np.ndarray, np.dtype, *kinds, core.multiarray._reconstruct, codecs.encode]


def load_checkpoint(path: Path) -> dict:
    """Read a checkpoint without running code from the file: a pickle that names anything else is refused."""
    with torch.serialization.safe_globals(_numpy_globals()):
        return torch.load(path, weights_only=True)


# options a rerun may change without changing what the saved generations mean
FREE_ON_RESUME = ("lr", "weight_decay", "minutes")


def _warn_if_options_changed(saved: dict, config: Config) -> None:
    now = asdict(config)
    changed = [f"{k} {saved[k]} -> {now[k]}" for k in now if k in saved and k not in FREE_ON_RESUME and saved[k] != now[k]]
    if changed:
        print("warning: resuming with other options than the checkpoint was made with: " + ", ".join(changed),
              file=sys.stderr, flush=True)


def _drop_unfinished(metrics: Path, generations: int) -> None:
    """Keep the lines of generations the checkpoint holds; a kill can leave a later or a half-written one."""
    if not metrics.exists():
        return
    kept = []
    lines = metrics.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, 1):
        try:
            if json.loads(line)["generation"] < generations:
                kept.append(line + "\n")
        except json.JSONDecodeError:
            if number < len(lines):  # only the last line can be half written; anything earlier is damage
                raise ValueError(f"{metrics} line {number} is not valid JSON; fix or remove it before resuming") from None
    _replace(metrics, lambda temporary: temporary.write_text("".join(kept), encoding="utf-8"))


def run(name: str, generations: int, config: Config = Config(), root: str | Path = ".") -> None:
    """Train until `generations` generations are done, resuming from the checkpoint if there is one."""
    if config.search not in ("puct", "gumbel"):
        raise ValueError(f"unknown search {config.search!r}")
    models = Path(root) / "models" / name
    metrics = Path(root) / "results" / f"{name}.jsonl"
    models.mkdir(parents=True, exist_ok=True)
    metrics.parent.mkdir(parents=True, exist_ok=True)
    rows = bench._first_per_band(bench.load_bench(config.bench), config.eval_limit)

    torch.manual_seed(config.seed)
    model = PolicyValueNet(config.filters, config.blocks)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    buffer = ReplayBuffer(config.window)
    rng = np.random.default_rng(config.seed)
    counters = {"generation": 0, "games": 0, "positions": 0, "selfplay_seconds": 0.0, "train_seconds": 0.0}
    if (models / "checkpoint.pt").exists():
        saved = load_checkpoint(models / "checkpoint.pt")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        for group in optimizer.param_groups:  # the options of this run win over the saved ones
            group.update(lr=config.lr, weight_decay=config.weight_decay)
        buffer.generations.extend(saved["buffer"])
        rng.bit_generator.state = saved["rng"]
        counters = saved["counters"]
        _warn_if_options_changed(saved.get("config", {}), config)
    _drop_unfinished(metrics, counters["generation"])

    with selfplay.SelfPlayPool(config.workers) as pool:
        for generation in range(counters["generation"], generations):
            if config.minutes and counters["selfplay_seconds"] + counters["train_seconds"] >= 60 * config.minutes:
                break
            start = clock()
            data = pool.play(model, config.games, config.sims, seed=config.seed * 1_000_000 + generation,
                             search=config.search)
            played = clock()
            buffer.add(data)
            losses = np.mean([train_step(model, optimizer, *buffer.sample(config.batch_size, rng))
                              for _ in range(config.steps)], axis=0)
            if not np.all(np.isfinite(losses)):  # stop before this generation is written anywhere
                raise FloatingPointError(f"generation {generation}: the loss is {losses.tolist()}")
            trained = clock()
            counters = {
                "generation": generation + 1,
                "games": counters["games"] + len(data.moves),
                "positions": counters["positions"] + len(data.value),
                "selfplay_seconds": counters["selfplay_seconds"] + played - start,
                "train_seconds": counters["train_seconds"] + trained - played,
            }
            line = {**counters, "generation": generation,
                    "policy_loss": float(losses[0]), "value_loss": float(losses[1]),
                    "game_length": len(data.value) / len(data.moves),
                    "accuracy": evaluate(model, rows, config.eval_sims)}
            # The checkpoint goes last: until it is written this generation is not done, and a rerun redoes it.
            with metrics.open("a", encoding="utf-8") as f:
                f.write(json.dumps(line) + "\n")
            torch.save(model.state_dict(), models / f"gen_{generation:03d}.pt")
            save_checkpoint(models / "checkpoint.pt", {
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "buffer": list(buffer.generations), "rng": rng.bit_generator.state,
                "counters": counters, "config": asdict(config)})
            shares = "  ".join(f"{band} {a['value']:.0%}" for band, a in line["accuracy"]["search"].items())
            print(f"generation {generation}: {counters['games']} games, loss {losses[0]:.3f}/{losses[1]:.3f}, "
                  f"{clock() - start:.0f} s, search value accuracy {shares}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m c4zero.train", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--generations", type=int, required=True)
    parser.add_argument("--root", default=".", help="folder that holds models/ and results/")
    for field in fields(Config):
        parser.add_argument("--" + field.name.replace("_", "-"), type=type(field.default), default=field.default)
    args = vars(parser.parse_args(argv))
    name, generations, root = args.pop("name"), args.pop("generations"), args.pop("root")
    run(name, generations, Config(**args), root)


if __name__ == "__main__":
    main()
