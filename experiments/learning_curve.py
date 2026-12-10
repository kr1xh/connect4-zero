"""Study 1, offline part: grade the saved weights of a training run.

    python -m experiments.learning_curve --name main --every 10

For every k-th generation, and the last one, this measures move accuracy on the whole benchmark,
value calibration, and conversion against the perfect solver for the raw policy and for search,
on the same positions the baselines played. Each result is results/<name>/eval/gen_NNN.json; a
finished one is not graded again, so a stopped run resumes. --generations grades the named ones
instead, and --out puts them in another folder (results/<name>/<out>) so other settings, such as
more simulations, keep their own results.

Grade after training has stopped. This reads the run's checkpoint.pt, and on Windows a file that
is open for reading cannot be swapped, which would stop the training run.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from c4zero import bench, train
from c4zero.mcts import Evaluator
from c4zero.net import NetEvaluator, PolicyValueNet

SEED = 0  # of the conversion sample, as in the baselines


def policy_agent(evaluator: Evaluator) -> bench.Agent:
    """Plays the legal column with the highest prior, without search."""
    def agent(pos):
        priors = evaluator([pos])[0][0]
        return max(pos.legal_moves(), key=priors.__getitem__)

    return agent


def load_model(models: Path, weights: Path) -> PolicyValueNet:
    config = train.load_checkpoint(models / "checkpoint.pt")["config"]  # the weights alone do not say their shape
    model = PolicyValueNet(config["filters"], config["blocks"])
    model.load_state_dict(torch.load(weights))
    return model


def grade(model: PolicyValueNet, rows: list[bench.Row], sims: int, positions: int) -> dict:
    evaluator = NetEvaluator(model)
    late = [r for r in rows if r.ply >= bench.CONVERSION_MIN_PLY]
    agents = {"policy": policy_agent(evaluator), "search": bench.mcts_agent(evaluator, sims, SEED)}
    return {"accuracy": train.evaluate(model, rows, sims),
            "calibration": bench.calibration(evaluator, rows),
            "conversion": {name: bench.conversion(agent, late, positions, SEED) for name, agent in agents.items()}}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--root", default=".", help="folder that holds models/ and results/")
    ap.add_argument("--bench", default=bench.DEFAULT_PATH)
    ap.add_argument("--every", type=int, default=1, help="grade each k-th generation, and the last")
    ap.add_argument("--generations", type=int, nargs="+", help="grade only these generations")
    ap.add_argument("--out", default="eval", help="folder under results/<name>/ for the results")
    ap.add_argument("--sims", type=int, default=50)
    ap.add_argument("--conversion", type=int, default=200, help="won and drawn positions to play out")
    args = ap.parse_args(argv)

    models = Path(args.root) / "models" / args.name
    out = Path(args.root) / "results" / args.name / args.out
    weights = {int(p.stem.split("_")[1]): p for p in models.glob("gen_*.pt")}
    if not weights:
        raise FileNotFoundError(f"no gen_*.pt in {models}")
    for generation in args.generations or ():
        if generation not in weights:
            raise FileNotFoundError(f"no gen_{generation:03d}.pt in {models}")
    out.mkdir(parents=True, exist_ok=True)
    rows = bench.load_bench(args.bench)
    settings = {"sims": args.sims, "conversion_positions": args.conversion}

    for generation in args.generations or sorted(weights):
        if not args.generations and generation % args.every and generation != max(weights):
            continue
        path = out / f"gen_{generation:03d}.json"
        if path.exists():
            done = json.loads(path.read_text(encoding="utf-8"))
            if {k: done[k] for k in settings} != settings:
                raise ValueError(f"{path.name} was graded with other settings; delete {out} to regrade")
            continue
        start = time.perf_counter()
        result = {"generation": generation, **settings,
                  **grade(load_model(models, weights[generation]), rows, args.sims, args.conversion)}
        result["seconds"] = round(time.perf_counter() - start, 1)
        # swapped in whole: a half-written file would be taken for a finished grade
        train._replace(path, lambda temporary: temporary.write_text(json.dumps(result) + "\n", encoding="utf-8"))
        print(f"generation {generation}: value MSE {result['calibration']['mse']['all']:.3f}, "
              f"wins kept {result['conversion']['search']['win_kept']}, {result['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
