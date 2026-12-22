"""Study 1's main run: train the pilot's winning settings for a time budget, then grade the weights.

    python -m experiments.study1 --name main --minutes 320

scripts/study1.vbs runs it with no console window. If training stops with an error (a worker
killed for memory, a file held open) it is started again from its checkpoint, up to 5 times.
Grading of every 25th generation and the last one follows (see experiments.learning_curve).
"""
import argparse
import time
import traceback
from dataclasses import replace

from c4zero import train
from experiments import learning_curve

NO_LIMIT = 100_000  # generations: the time budget ends the run first
PAUSE_SECONDS = 30  # before a restart, for the machine to settle


def run(name: str, minutes: float, every: int = 25, conversion: int = 200, attempts: int = 5, root=".",
        config: train.Config | None = None, wait=time.sleep) -> None:
    config = replace(config or train.Config(), minutes=minutes)
    for attempt in range(1, attempts + 1):
        try:
            train.run(name, NO_LIMIT, config, root)
            break
        except Exception as error:  # an interrupt (KeyboardInterrupt) is not one, and stops the run
            print(f"attempt {attempt} of {attempts} stopped: {error!r}", flush=True)
            traceback.print_exc()
            if attempt == attempts:
                raise
            wait(PAUSE_SECONDS)
    learning_curve.main(["--name", name, "--root", str(root), "--bench", config.bench,
                         "--every", str(every), "--conversion", str(conversion)])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--minutes", type=float, required=True, help="self-play and training time, as in c4zero.train")
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--conversion", type=int, default=200)
    ap.add_argument("--root", default=".")
    args = ap.parse_args(argv)
    run(args.name, args.minutes, args.every, args.conversion, root=args.root)
    print("study1 finished", flush=True)


if __name__ == "__main__":
    main()
