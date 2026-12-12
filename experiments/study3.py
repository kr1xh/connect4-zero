"""Study 3: nets trained from scratch with PUCT or Gumbel self-play at 2, 4, 8 and 16 simulations.

    python -m experiments.study3 --minutes 30

Eight runs, one after the other, each named s3-<search>-<simulations> and given the same time budget of
self-play and training (see experiments.study1 for the restarts and the grading of the first and last
generation). The last generation is then graded by both searches at the run's own budget
(experiments.gumbel_check). Started again it skips the finished runs and resumes the others.
"""
import argparse
import time
from dataclasses import replace
from pathlib import Path

from c4zero import train
from experiments import gumbel_check, study1

BUDGETS = (2, 4, 8, 16)
SEARCHES = ("puct", "gumbel")
RUNS = [(search, sims) for sims in BUDGETS for search in SEARCHES]
CONVERSION = 20  # positions played out in the full grade; Study 3 does not use that half, so keep it short


def name_of(search: str, sims: int) -> str:
    return f"s3-{search}-{sims}"


def last_generation(root, name: str) -> int | None:
    done = [int(p.stem.split("_")[1]) for p in (Path(root) / "models" / name).glob("gen_*.pt")]
    return max(done, default=None)


def finished(root, name: str) -> bool:
    last = last_generation(root, name)
    return last is not None and (Path(root) / "results" / name / "gumbel-check" / f"gen_{last:03d}.json").exists()


def run(minutes: float, runs=RUNS, root=".", config: train.Config | None = None, attempts: int = 5,
        wait=time.sleep) -> None:
    for search, _ in runs:
        if search not in SEARCHES:
            raise ValueError(f"unknown search {search!r}")
    for search, sims in runs:
        name = name_of(search, sims)
        if finished(root, name):
            print(f"{name}: finished, skipped", flush=True)
            continue
        config_here = replace(config or train.Config(), sims=sims, search=search)
        study1.run(name, minutes, every=study1.NO_LIMIT, conversion=CONVERSION, attempts=attempts, root=root,
                   config=config_here, wait=wait)
        gumbel_check.main(["--name", name, "--generation", str(last_generation(root, name)), "--budgets", str(sims),
                           "--root", str(root), "--bench", config_here.bench])
        print(f"{name}: done", flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, required=True, help="self-play and training time of each run")
    ap.add_argument("--root", default=".")
    ap.add_argument("--workers", type=int, default=train.Config().workers, help="self-play processes")
    args = ap.parse_args(argv)
    run(args.minutes, root=args.root, config=replace(train.Config(), workers=args.workers))
    print("study3 finished", flush=True)


if __name__ == "__main__":
    main()
