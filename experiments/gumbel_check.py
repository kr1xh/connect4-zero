"""Smoke check of the Gumbel search: one saved net graded with PUCT and with Gumbel at small budgets.

    python -m experiments.gumbel_check --name main --generation 463 --budgets 2 4 8 16

Prints one table (raw policy, then each search at each budget) and writes
results/<name>/gumbel-check/gen_NNN.json. Gumbel runs without root noise. Always grades again.
"""
import argparse
import inspect
import json
import time
from pathlib import Path

from c4zero import bench, train
from c4zero.gumbel import run_gumbel
from experiments import baselines, learning_curve

SEARCHES = ("puct", "gumbel")
LABELS = {"puct": "PUCT", "gumbel": "Gumbel"}


def cells(accuracy: dict) -> str:
    """Value / exact in percent for each band; a band the benchmark lacks is a dash."""
    return " | ".join(f"{100 * accuracy[b]['value']:.1f} / {100 * accuracy[b]['exact']:.1f}" if b in accuracy else "-"
                      for b in baselines.BAND_NAMES)


def table(data: dict) -> str:
    budgets = data["settings"]["budgets"]
    lines = ["| Search | " + " | ".join(baselines.BAND_NAMES.values()) + " | Seconds |",
             "|---|" + "---|" * (len(baselines.BAND_NAMES) + 1),
             f"| Raw policy | {cells(data['policy'])} | - |"]
    for search in SEARCHES:
        for budget in budgets:
            result = data[search][str(budget)]
            lines.append(f"| {LABELS[search]}, {budget} simulations | {cells(result['accuracy'])} | {result['seconds']:.1f} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--generation", type=int, required=True)
    ap.add_argument("--budgets", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--root", default=".", help="folder that holds models/ and results/")
    ap.add_argument("--bench", default=bench.DEFAULT_PATH)
    ap.add_argument("--chunk", type=int, default=500)
    args = ap.parse_args(argv)
    if min(args.budgets) < 1:
        raise ValueError("a budget of 0 is the raw policy, not a search")
    models = Path(args.root) / "models" / args.name
    weights = models / f"gen_{args.generation:03d}.pt"
    if not weights.exists():
        raise FileNotFoundError(f"no {weights.name} in {models}")

    model = learning_curve.load_model(models, weights)
    rows = bench.load_bench(args.bench)
    budgets = sorted(set(args.budgets))
    defaults = inspect.signature(run_gumbel).parameters
    data = {"settings": {"generation": args.generation, "budgets": budgets, "chunk": args.chunk, "bench": str(args.bench),
                         "gumbel_scale": 0.0,
                         **{k: defaults[k].default for k in ("c_visit", "c_scale", "max_considered")}}}
    for budget in budgets:
        for search in SEARCHES:
            start = time.perf_counter()
            result = train.evaluate(model, rows, budget, chunk=args.chunk, search=search)
            seconds = round(time.perf_counter() - start, 2)
            data.setdefault("policy", result["policy"])
            data.setdefault(search, {})[str(budget)] = {"accuracy": result["search"], "seconds": seconds}

    out = Path(args.root) / "results" / args.name / "gumbel-check"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"gen_{args.generation:03d}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(table(data))


if __name__ == "__main__":
    main()
