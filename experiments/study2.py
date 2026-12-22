"""Study 2: how much does search add to the raw policy, and does that shrink as the net learns?

    python -m experiments.study2 --name main                # grade: hours, see below
    python -m experiments.study2 --name main --replot       # figure and REPORT tables from the saved grades

Each checkpoint is graded on the whole benchmark with the raw policy and with search at each budget.
Only the last checkpoint is played out against the solver (conversion), at the budgets in
--conversion-budgets. Results go to results/<name>/study2-s<budget> and study2-conv-s<budget>, one
file per generation (see experiments.learning_curve). A finished grade is not repeated, so a stopped
run resumes. If a grade stops with an error it is started again, up to 5 times.

The raw policy is the `policy` result of any grade. Search with 0 simulations visits nothing and
would play the centre-first tie-break, so 0 is not a budget.
"""
import argparse
import math
import time
import traceback
from pathlib import Path

from experiments import baselines, learning_curve

CHECKPOINTS = (25, 232, 463)  # the first big jump, the middle and the end of the main run
BUDGETS = (25, 100, 400, 1600)
CONVERSION_BUDGETS = (25, 100, 400)
PAUSE_SECONDS = 30  # before a retry, for the machine to settle
MARKERS = {kind: (f"<!-- study2-{kind}:begin -->", f"<!-- study2-{kind}:end -->")
           for kind in ("accuracy", "gain-value", "gain-exact", "conversion")}
METRICS = ("value", "exact")


def acc_folder(sims: int) -> str:
    return f"study2-s{sims}"


def conv_folder(sims: int) -> str:
    return f"study2-conv-s{sims}"


def run(name: str, generations=CHECKPOINTS, budgets=BUDGETS, conversion_budgets=CONVERSION_BUDGETS, conversion: int = 200,
        attempts: int = 5, root=".", bench_path: str | None = None, wait=time.sleep) -> None:
    """Grade from the cheapest budget to the costliest, so a stopped run leaves the most results."""
    if 0 in budgets:
        raise ValueError("0 simulations is the raw policy, which every grade already holds; it is not a search budget")
    common = ["--name", name, "--root", str(root)] + (["--bench", bench_path] if bench_path else [])
    calls = []
    for sims in sorted(budgets):
        calls.append([*common, "--generations", *map(str, generations), "--sims", str(sims), "--out", acc_folder(sims),
                      "--conversion", "0"])
        if sims in conversion_budgets:
            calls.append([*common, "--generations", str(generations[-1]), "--sims", str(sims), "--out", conv_folder(sims),
                          "--conversion", str(conversion)])
    for call in calls:
        for attempt in range(1, attempts + 1):
            try:
                learning_curve.main(call)
                break
            except Exception as error:  # an interrupt (KeyboardInterrupt) is not one, and stops the run
                print(f"{call[call.index('--out') + 1]}: attempt {attempt} of {attempts} stopped: {error!r}", flush=True)
                traceback.print_exc()
                if attempt == attempts:
                    raise
                wait(PAUSE_SECONDS)


def load(root, name: str, generations, budgets, conversion_budgets) -> dict:
    """{"policy": {generation: accuracy}, "search": {(generation, budget): accuracy}, "conversion": {budget: result}}."""
    results = Path(root) / "results" / name
    data = {"policy": {}, "search": {}, "conversion": {}}
    for sims in sorted(budgets):
        folder = results / acc_folder(sims)
        grades = {g["generation"]: g for g in learning_curve.load_grades(folder)}
        for generation in generations:
            if generation not in grades:
                raise FileNotFoundError(f"no gen_{generation:03d}.json in {folder}")
            data["policy"].setdefault(generation, grades[generation]["accuracy"]["policy"])
            data["search"][(generation, sims)] = grades[generation]["accuracy"]["search"]
    for sims in conversion_budgets:
        grades = {g["generation"]: g for g in learning_curve.load_grades(results / conv_folder(sims))}
        if generations[-1] not in grades:
            raise FileNotFoundError(f"no gen_{generations[-1]:03d}.json in {results / conv_folder(sims)}")
        data["conversion"][sims] = grades[generations[-1]]["conversion"]
    return data


def verdict(early: tuple[float, float], final: tuple[float, float], n: int) -> tuple[str, float]:
    """Did the gain of search over the policy change between two checkpoints, by more than 2 standard errors?

    early and final are (policy, search) accuracies as shares of n positions. The standard error is
    unpaired, so it is conservative: the same positions are graded for both nets.
    """
    difference = (final[1] - final[0]) - (early[1] - early[0])
    error = math.sqrt(sum(p * (1 - p) / n for p in (*early, *final)))
    if difference < -2 * error:
        return "shrinks", difference
    return ("grows" if difference > 2 * error else "no clear change"), difference


def _sims(sims: int) -> str:
    return f"{sims:,} simulations"


def accuracy_table(data: dict, generations, budgets) -> str:
    bands = list(baselines.BAND_NAMES)
    lines = ["| Checkpoint | Search | " + " | ".join(baselines.BAND_NAMES[b] for b in bands) + " |",
             "|---|---|" + "---|" * len(bands)]
    for generation in generations:
        rows = [("Raw policy", data["policy"][generation])] + [(_sims(s), data["search"][(generation, s)]) for s in budgets]
        for label, accuracy in rows:
            cells = [f"{baselines._pct(accuracy[b]['value'])} / {baselines._pct(accuracy[b]['exact'])}" for b in bands]
            lines.append(f"| Generation {generation} | {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def gain_table(data: dict, generations, budgets, metric: str) -> str:
    """Gain of search over the raw policy, in points, at the first and the last checkpoint, with the verdict."""
    early, final = generations[0], generations[-1]
    bands = list(baselines.BAND_NAMES)
    lines = ["| Search | " + " | ".join(baselines.BAND_NAMES[b] for b in bands) + " |", "|---|" + "---|" * len(bands)]
    for sims in budgets:
        cells = []
        for b in bands:
            pair = lambda g: (data["policy"][g][b][metric], data["search"][(g, sims)][b][metric])
            result, _ = verdict(pair(early), pair(final), data["policy"][early][b]["n"])
            gain = lambda g: 100 * (pair(g)[1] - pair(g)[0])
            cells.append(f"{gain(early):+.1f} → {gain(final):+.1f} ({result})")
        lines.append(f"| {_sims(sims)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def conversion_table(data: dict, generation: int, budgets) -> str:
    first = data["conversion"][budgets[0]]["policy"]
    rows = [("Raw policy", first)] + [(_sims(s), data["conversion"][s]["search"]) for s in budgets]
    lines = [f"| Generation {generation} | Wins kept | Draws held |", "|---|---|---|"]
    lines += [f"| {label} | {baselines._pct(c['win_kept'])} | {baselines._pct(c['draw_kept'])} |" for label, c in rows]
    return "\n".join(lines) + "\n"


def plot(data: dict, rollout: dict, generations, budgets, path: Path) -> None:
    """Accuracy against search budget, one line per checkpoint: value on the top row, exact on the bottom."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    bands = list(baselines.BAND_NAMES)
    fig, axes = plt.subplots(2, len(bands), figsize=(12, 6.6), facecolor=baselines.SURFACE)
    xs = range(len(budgets) + 1)
    for row, metric in enumerate(METRICS):
        for ax, band in zip(axes[row], bands):
            ax.set_facecolor(baselines.SURFACE)
            ax.set_axisbelow(True)
            ax.grid(True, axis="y", color=baselines.GRID, linewidth=0.8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(baselines.GRID)
            ax.tick_params(colors=baselines.INK_2, labelsize=9)
            reference = 100 * rollout["accuracy"][band][metric]
            ax.axhline(reference, color=baselines.INK_2, linewidth=1.3, linestyle=(0, (5, 3)))
            values = [reference]
            for generation, color in zip(generations, baselines.COLORS):
                ys = [100 * data["policy"][generation][band][metric]] + [100 * data["search"][(generation, s)][band][metric] for s in budgets]
                ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=4)
                values += ys
            ax.set_ylim(min(values) - 4, min(max(values) + 4, 101))
            ax.set_xticks(list(xs), ["policy"] + [f"{s:,}" for s in budgets])
            ax.set_title(f"Plies {baselines.BAND_NAMES[band]}: {metric} accuracy", color=baselines.INK, fontsize=10, loc="left")
        axes[row, 0].set_ylabel("% of benchmark positions", color=baselines.INK_2, fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("simulations per move", color=baselines.INK_2, fontsize=9)
    handles = [Line2D([], [], color=c, linewidth=2, marker="o", markersize=4, label=f"generation {g}")
               for g, c in zip(generations, baselines.COLORS)]
    handles.append(Line2D([], [], color=baselines.INK_2, linewidth=1.3, linestyle=(0, (5, 3)), label="pure-rollout baseline, 1,000 simulations"))
    fig.legend(handles=handles, frameon=False, fontsize=9, labelcolor=baselines.INK, ncol=len(handles),
               loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=baselines.SURFACE)
    plt.close(fig)


def replot(root, name: str, generations, budgets, conversion_budgets) -> None:
    """Figure and REPORT tables from saved grades; grades nothing."""
    root = Path(root)
    data = load(root, name, generations, budgets, conversion_budgets)
    rollout = baselines.json.loads((root / "results" / "baselines" / "rollout.json").read_text(encoding="utf-8"))
    plot(data, rollout, generations, budgets, root / "docs" / "figures" / "search_vs_net.png")
    tables = {"accuracy": accuracy_table(data, generations, budgets),
              "gain-value": gain_table(data, generations, budgets, "value"),
              "gain-exact": gain_table(data, generations, budgets, "exact"),
              "conversion": conversion_table(data, generations[-1], conversion_budgets)}
    for kind, text in tables.items():
        baselines.update_report(root / "REPORT.md", text, *MARKERS[kind])
    print(f"wrote {root / 'docs' / 'figures' / 'search_vs_net.png'} and {len(tables)} tables in {root / 'REPORT.md'}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--generations", type=int, nargs="+", default=list(CHECKPOINTS))
    ap.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    ap.add_argument("--conversion-budgets", type=int, nargs="*", default=list(CONVERSION_BUDGETS))
    ap.add_argument("--conversion", type=int, default=200, help="won and drawn positions to play out for the final net")
    ap.add_argument("--bench", default=None)
    ap.add_argument("--replot", action="store_true", help="draw the figure and tables from saved grades, grade nothing")
    args = ap.parse_args(argv)
    if args.replot:
        return replot(args.root, args.name, args.generations, args.budgets, args.conversion_budgets)
    run(args.name, args.generations, args.budgets, args.conversion_budgets, args.conversion, root=args.root, bench_path=args.bench)
    print("study2 finished", flush=True)


if __name__ == "__main__":
    main()
