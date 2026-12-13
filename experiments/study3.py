"""Study 3: nets trained from scratch with PUCT or Gumbel self-play at 2, 4, 8 and 16 simulations.

    python -m experiments.study3 --minutes 40 --workers 4

Eight runs, one after the other, each named s3-<search>-<simulations> and given the same time budget of
self-play and training (see experiments.study1 for the restarts and the grading of the first and last
generation). The last generation is then graded by both searches at the run's own budget
(experiments.gumbel_check). Started again it skips the finished runs and resumes the others.

    python -m experiments.study3 --replot

draws docs/figures/study3_games.png and study3_minutes.png and fills the Study 3 tables in REPORT.md from the
saved files, grading nothing.
"""
import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

from c4zero import train
from experiments import baselines, gumbel_check, study1

BUDGETS = (2, 4, 8, 16)
SEARCHES = ("puct", "gumbel")
RUNS = [(search, sims) for sims in BUDGETS for search in SEARCHES]
LABELS = {"puct": "PUCT", "gumbel": "Gumbel"}
MARKERS = {kind: (f"<!-- study3-{kind}:begin -->", f"<!-- study3-{kind}:end -->")
           for kind in ("health", "policy", "search", "own", "common")}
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


def load(root, runs=RUNS) -> dict:
    """Per run: the metrics line of every generation, the last full grade and the own-search check."""
    results, data = Path(root) / "results", {}
    for search, sims in runs:
        name = name_of(search, sims)
        rows = [json.loads(line) for line in (results / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
        last = f"gen_{rows[-1]['generation']:03d}.json"
        data[(search, sims)] = {"rows": rows} | {
            kind: json.loads((results / name / folder / last).read_text(encoding="utf-8"))
            for kind, folder in (("eval", "eval"), ("check", "gumbel-check"))}
    return data


def rolling(values: list[float], k: int) -> list[float]:
    """Mean of each value and the up to k - 1 before it."""
    return [sum(values[max(0, i - k + 1):i + 1]) / len(values[max(0, i - k + 1):i + 1]) for i in range(len(values))]


def mean_exact(accuracy: dict) -> float:
    """Exact-move accuracy in percent, averaged over the ply bands."""
    return 100 * sum(band["exact"] for band in accuracy.values()) / len(accuracy)


def curve(run: dict, half: str, k: int = 5) -> tuple[list, list, list]:
    """Games, minutes of self-play and training, and the rolling accuracy of each generation's own grade.

    `half` is "search" (PUCT, 50 simulations) or "policy" (the raw policy, no search).
    """
    rows = run["rows"]
    return ([r["games"] for r in rows], [(r["selfplay_seconds"] + r["train_seconds"]) / 60 for r in rows],
            rolling([mean_exact(r["accuracy"][half]) for r in rows], k))


def cells(accuracy: dict) -> str:
    return " | ".join(f"{baselines._pct(accuracy[b]['value'])} / {baselines._pct(accuracy[b]['exact'])}"
                      if b in accuracy else "–" for b in baselines.BAND_NAMES)


def final_table(data: dict, which: str) -> str:
    """Value / exact accuracy per band of each run's last generation on the whole benchmark.

    `which`: "policy" (raw), "search" (PUCT, 50 simulations) or "own" (the search it trained with, at its budget).
    """
    lines = ["| Trained with | Simulations | Games | Minutes | " + " | ".join(baselines.BAND_NAMES.values()) + " |",
             "|---|" + "---|" * (3 + len(baselines.BAND_NAMES))]
    for (search, sims), run in data.items():
        accuracy = (run["check"][search][str(sims)]["accuracy"] if which == "own" else run["eval"]["accuracy"][which])
        last = run["rows"][-1]
        minutes = (last["selfplay_seconds"] + last["train_seconds"]) / 60
        lines.append(f"| {LABELS[search]} | {sims} | {last['games']:,} | {minutes:.1f} | {cells(accuracy)} |")
    return "\n".join(lines) + "\n"


def health_table(data: dict) -> str:
    """How training went: a value loss near 0 and short games mean every self-play game is the same one."""
    lines = ["| Trained with | Simulations | Generations | Games | Game length | Value loss |", "|---|---|---|---|---|---|"]
    for (search, sims), run in data.items():
        last = run["rows"][-1]
        lines.append(f"| {LABELS[search]} | {sims} | {len(run['rows'])} | {last['games']:,} | {last['game_length']:.1f} "
                     f"| {last['value_loss']:.3f} |")
    return "\n".join(lines) + "\n"


def common_table(data: dict, k: int = 5) -> str:
    """Each pair at the last generation both reached, so both have seen the same number of games."""
    lines = ["| Simulations | Generation | Games | PUCT-trained, raw policy | Gumbel-trained, raw policy "
             "| PUCT-trained, PUCT 50 | Gumbel-trained, PUCT 50 |", "|---|---|---|---|---|---|---|"]
    for sims in sorted({n for _, n in data}):
        pair = {s: data[(s, sims)] for s in SEARCHES}
        g = min(len(run["rows"]) for run in pair.values()) - 1
        cols = [curve(pair[s], half, k)[2][g] for half in ("policy", "search") for s in SEARCHES]
        lines.append(f"| {sims} | {g} | {pair['puct']['rows'][g]['games']:,} | " + " | ".join(f"{c:.1f}" for c in cols) + " |")
    return "\n".join(lines) + "\n"


def plot(data: dict, x: str, path: Path) -> None:
    """Accuracy of the nets while they train, one column per budget: PUCT 50 search above, raw policy below.

    `x` is "games" or "minutes". Blue nets trained with PUCT, orange with Gumbel; each line is the rolling mean
    of the exact-move accuracy over the four ply bands, from the benchmark rows graded every generation.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    budgets = sorted({n for _, n in data})
    fig, axes = plt.subplots(2, len(budgets), figsize=(12, 6.4), facecolor=baselines.SURFACE, squeeze=False)
    colors = dict(zip(SEARCHES, baselines.COLORS))
    for r, half in enumerate(("search", "policy")):
        curves = {key: curve(run, half) for key, run in data.items()}
        every = [y for _, _, ys in curves.values() for y in ys]
        for ax, sims in zip(axes[r], budgets):
            ax.set_facecolor(baselines.SURFACE)
            ax.set_axisbelow(True)
            ax.grid(True, axis="y", color=baselines.GRID, linewidth=0.8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(baselines.GRID)
            ax.tick_params(colors=baselines.INK_2, labelsize=9)
            for search in SEARCHES:
                games, minutes, ys = curves[(search, sims)]
                ax.plot([g / 1000 for g in games] if x == "games" else minutes, ys, color=colors[search], linewidth=2)
            ax.set_ylim(min(every) - 2, max(every) + 2)
            if r == 0:
                ax.set_title(f"{sims} simulations", color=baselines.INK, fontsize=10, loc="left")
            if sims == budgets[0]:
                ax.set_ylabel(("PUCT 50 search" if half == "search" else "Raw policy") + ": exact moves, %",
                              color=baselines.INK_2, fontsize=9)
        for ax in axes[1]:
            ax.set_xlabel("games played (thousands)" if x == "games" else "minutes of self-play and training",
                          color=baselines.INK_2, fontsize=9)
    fig.legend(handles=[Line2D([], [], color=colors[s], linewidth=2, label=f"trained with {LABELS[s]}") for s in SEARCHES],
               frameon=False, fontsize=9, labelcolor=baselines.INK, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=baselines.SURFACE)
    plt.close(fig)


def replot(root=".") -> None:
    """Figures and REPORT tables from the saved files; grades nothing."""
    root = Path(root)
    data = load(root)
    for x in ("games", "minutes"):
        plot(data, x, root / "docs" / "figures" / f"study3_{x}.png")
    tables = {"health": health_table(data), "policy": final_table(data, "policy"), "search": final_table(data, "search"),
              "own": final_table(data, "own"), "common": common_table(data)}
    for kind, text in tables.items():
        baselines.update_report(root / "REPORT.md", text, *MARKERS[kind])
    print(f"wrote two figures in {root / 'docs' / 'figures'} and {len(tables)} tables in {root / 'REPORT.md'}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, help="self-play and training time of each run")
    ap.add_argument("--root", default=".")
    ap.add_argument("--workers", type=int, default=train.Config().workers, help="self-play processes")
    ap.add_argument("--replot", action="store_true", help="draw the figures and tables from saved results, train nothing")
    args = ap.parse_args(argv)
    if args.replot:
        return replot(args.root)
    if args.minutes is None:
        ap.error("--minutes is required unless --replot")
    run(args.minutes, root=args.root, config=replace(train.Config(), workers=args.workers))
    print("study3 finished", flush=True)


if __name__ == "__main__":
    main()
