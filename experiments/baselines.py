"""Baselines: how well do random play, a one-ply heuristic and pure-rollout MCTS play, by the solver's grading?

Each agent picks one move in every benchmark position (move accuracy per ply band), then plays
won and drawn positions out against the perfect solver (conversion).

    python -m experiments.baselines            # under an hour on a 4-core CPU, mostly the rollout agent
    python -m experiments.baselines --replot   # figure and REPORT table from the saved results

An agent whose results/baselines/<agent>.json exists is not run again; delete the file to rerun it.
Writes docs/figures/baselines.png and the table between the baselines markers in REPORT.md.
"""
import argparse
import json
from pathlib import Path

from c4zero import bench

AGENTS = {"random": "Random", "heuristic": "One-ply heuristic", "rollout": "Pure-rollout MCTS, 1,000 simulations"}
BEGIN, END = "<!-- baselines:begin -->", "<!-- baselines:end -->"
BAND_NAMES = {"4-9": "4–9", "10-19": "10–19", "20-29": "20–29", "30+": "30+"}

INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]  # validated categorical slots 1-3, in AGENTS order


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.1f}"


def table(results: list[dict]) -> str:
    """Markdown table: value / exact accuracy per band, then conversion, one row per agent."""
    bands = list(BAND_NAMES)
    lines = ["| Agent | " + " | ".join(BAND_NAMES[b] for b in bands) + " | Wins kept | Draws held | Minutes |",
             "|---|" + "---|" * (len(bands) + 3)]
    for r in results:
        acc, conv = r["accuracy"], r["conversion"] or {}
        cells = [f"{_pct(acc[b]['value'])} / {_pct(acc[b]['exact'])}" if b in acc else "–" for b in bands]
        cells += [_pct(conv.get("win_kept")), _pct(conv.get("draw_kept")), f"{r['seconds'] / 60:.1f}"]
        lines.append(f"| {AGENTS[r['agent']]} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def update_report(path: Path, text: str, begin: str = BEGIN, end: str = END) -> None:
    report = path.read_text(encoding="utf-8")
    head, rest = report.split(begin, 1)
    _, tail = rest.split(end, 1)
    path.write_text(f"{head}{begin}\n{text}{end}{tail}", encoding="utf-8")


def plot(results: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), facecolor=SURFACE,
                                      gridspec_kw={"width_ratios": [2, 1]})
    for ax in (left, right):
        ax.set_facecolor(SURFACE)
        ax.set_axisbelow(True)
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK_2, labelsize=9)
        ax.set_ylim(0, 100)

    width = 0.8 / len(results)
    for i, (r, color) in enumerate(zip(results, COLORS)):
        offset = (i - (len(results) - 1) / 2) * width
        bands = [b for b in BAND_NAMES if b in r["accuracy"]]
        xs = [list(BAND_NAMES).index(b) + offset for b in bands]
        left.bar(xs, [100 * r["accuracy"][b]["value"] for b in bands], width * 0.92, color=color,
                 label=AGENTS[r["agent"]])
        conv = r["conversion"] or {}
        kept = [(j + offset, 100 * conv[k]) for j, k in enumerate(("win_kept", "draw_kept")) if conv.get(k) is not None]
        right.bar([x for x, _ in kept], [y for _, y in kept], width * 0.92, color=color)

    left.set_xticks(range(len(BAND_NAMES)), [f"ply {b}" for b in BAND_NAMES.values()])
    left.set_title("Move keeps the best outcome (value accuracy)", color=INK, fontsize=11, loc="left")
    left.set_ylabel("% of benchmark positions", color=INK_2, fontsize=9)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, labelcolor=INK, ncol=len(results),
               loc="upper left", bbox_to_anchor=(0.05, 1.0))
    right.set_xticks([0, 1], ["won positions\nwon", "drawn positions\nnot lost"])
    right.set_title("Against the perfect solver", color=INK, fontsize=11, loc="left")
    right.set_ylabel("% of positions played out", color=INK_2, fontsize=9)

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main(argv=None) -> list[dict]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replot", action="store_true", help="only redraw from saved results")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--bench", default=str(bench.DEFAULT_PATH))
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    results_dir = out / "results" / "baselines"

    if not args.replot:
        for agent in AGENTS:
            path = results_dir / f"{agent}.json"
            if not path.exists():
                print(f"evaluating {agent}", flush=True)
                bench.evaluate(agent, args.bench, path)

    results = [json.loads((results_dir / f"{a}.json").read_text(encoding="utf-8")) for a in AGENTS]
    plot(results, out / "docs" / "figures" / "baselines.png")
    update_report(out / "REPORT.md", table(results))
    print(table(results))
    return results


if __name__ == "__main__":
    main()
