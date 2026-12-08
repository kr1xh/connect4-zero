"""The pilot that picks the main run's settings: one change from the default at a time.

    python -m experiments.pilot          # about 80 minutes; scripts/pilot.vbs runs it with no window

Each config trains for the same self-play and training time, then its last net is graded on the
whole benchmark. A config whose results/pilot/<name>.json exists is skipped, and an unfinished one
resumes from its checkpoint.
"""
import argparse
import json
from pathlib import Path

from c4zero import bench, train
from c4zero.net import NetEvaluator
from experiments import learning_curve

MINUTES = 12
CONFIGS = {
    "base": {},
    "net32": {"filters": 32},
    "sims100": {"sims": 100},
    "lr3e-3": {"lr": 3e-3},
    "games96": {"games": 96},  # half the games per generation, so twice the training per game
}
NO_LIMIT = 10_000  # generations: the time budget ends a config first
EARLY_BANDS = ("4-9", "10-19")  # the later bands are high before any training and cannot separate configs


def grade(root: Path, name: str, bench_path: str, sims: int) -> dict:
    models = root / "models" / f"pilot-{name}"
    counters = train.load_checkpoint(models / "checkpoint.pt")["counters"]
    model = learning_curve.load_model(models, models / f"gen_{counters['generation'] - 1:03d}.pt")
    rows = bench.load_bench(bench_path)
    return {"name": name, "generations": counters["generation"], "games": counters["games"],
            "selfplay_seconds": counters["selfplay_seconds"], "train_seconds": counters["train_seconds"],
            "accuracy": train.evaluate(model, rows, sims),
            "calibration": bench.calibration(NetEvaluator(model), rows)}


def early(accuracy: dict) -> float:
    return 100 * sum(accuracy[band]["value"] for band in EARLY_BANDS) / len(EARLY_BANDS)


def table(results: list[dict]) -> str:
    lines = ["| Config | Generations | Games | Early bands, search | 4–9 | 10–19 | Early bands, raw policy | Value MSE |",
             "|---|---|---|---|---|---|---|---|"]
    for r in results:
        search, policy = r["accuracy"]["search"], r["accuracy"]["policy"]
        mse = r["calibration"]["mse"]["all"]
        lines.append(f"| {r['name']} | {r['generations']} | {r['games']} | {early(search):.1f} | "
                     f"{100 * search['4-9']['value']:.1f} | {100 * search['10-19']['value']:.1f} | "
                     f"{early(policy):.1f} | {mse:.3f} |")
    return "\n".join(lines) + "\n"


def run(root: str | Path = ".", bench_path: str = bench.DEFAULT_PATH, minutes: float = MINUTES,
        configs: dict = CONFIGS, overrides: dict = {}, grade_sims: int = 50) -> list[dict]:
    root = Path(root)
    out = root / "results" / "pilot"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for name, change in configs.items():
        path = out / f"{name}.json"
        if not path.exists():
            print(f"config {name}: {change or 'default'}", flush=True)
            config = train.Config(**{**overrides, **change, "bench": bench_path, "minutes": minutes})
            train.run(f"pilot-{name}", NO_LIMIT, config, root)
            text = json.dumps(grade(root, name, bench_path, grade_sims)) + "\n"
            train._replace(path, lambda temporary: temporary.write_text(text, encoding="utf-8"))
        results.append(json.loads(path.read_text(encoding="utf-8")))
    return results


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--minutes", type=float, default=MINUTES)
    args = ap.parse_args(argv)
    print(table(run(args.root, minutes=args.minutes)))
    print("pilot finished", flush=True)


if __name__ == "__main__":
    main()
