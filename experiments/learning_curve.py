"""Study 1, offline part: grade the saved weights of a training run.

    python -m experiments.learning_curve --name main --every 10
    python -m experiments.learning_curve --name main --replot --compare eval-1000

For every k-th generation, and the last one, this measures move accuracy on the whole benchmark,
value calibration, and conversion against the perfect solver for the raw policy and for search,
on the same positions the baselines played. Each result is results/<name>/eval/gen_NNN.json; a
finished one is not graded again, so a stopped run resumes; it also records the benchmark, the weights
and the seed it used, and a finished one made with others stops the run. --generations grades the named ones
instead, and --out puts them in another folder (results/<name>/<out>) so other settings, such as
more simulations, keep their own results.

--replot grades nothing: it draws docs/figures/learning_curve.png from the saved grades and puts the
table between the study1 markers in REPORT.md. --compare names more folders of grades (the same
generation at more simulations) to add to the table and the figure.

Grade after training has stopped. This reads the run's checkpoint.pt, and on Windows a file that
is open for reading cannot be swapped, which would stop the training run.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from c4zero import bench, train
from c4zero.game import WIDTH
from c4zero.mcts import Evaluator
from c4zero.net import NetEvaluator, PolicyValueNet
from experiments import baselines

SEED = 0  # of the conversion sample, as in the baselines
BEGIN, END = "<!-- study1:begin -->", "<!-- study1:end -->"
NET, NET_2, REF = baselines.COLORS[0], baselines.COLORS[1], baselines.INK_2


def policy_agent(evaluator: Evaluator) -> bench.Agent:
    """Plays the legal column with the highest prior, without search."""
    def agent(pos):
        priors = evaluator([pos])[0][0]
        return max(pos.legal_moves(), key=priors.__getitem__)

    return agent


def load_model(models: Path, weights: Path) -> PolicyValueNet:
    config = train.load_checkpoint(models / "checkpoint.pt")["config"]  # the weights alone do not say their shape
    model = PolicyValueNet(config["filters"], config["blocks"])
    model.load_state_dict(torch.load(weights, weights_only=True))
    return model


def grade(model: PolicyValueNet, rows: list[bench.Row], sims: int, positions: int) -> dict:
    evaluator = NetEvaluator(model)
    late = [r for r in rows if r.ply >= bench.CONVERSION_MIN_PLY]
    agents = {"policy": policy_agent(evaluator), "search": bench.mcts_agent(evaluator, sims, SEED)}
    return {"accuracy": train.evaluate(model, rows, sims),
            "calibration": bench.calibration(evaluator, rows),
            "conversion": {name: bench.conversion(agent, late, positions, SEED) for name, agent in agents.items()}}


def load_grades(folder: Path) -> list[dict]:
    grades = [json.loads(p.read_text(encoding="utf-8")) for p in Path(folder).glob("gen_*.json")]
    if not grades:
        raise FileNotFoundError(f"no gen_*.json in {folder}")
    return sorted(grades, key=lambda g: g["generation"])


def series(grades: list[dict], metrics: Path) -> dict:
    """Search results of each grade in %, with the games played and the minutes of self-play and training by then."""
    counted = {}
    for line in Path(metrics).read_text(encoding="utf-8").splitlines():
        m = json.loads(line)
        counted[m["generation"]] = (m["games"], (m["selfplay_seconds"] + m["train_seconds"]) / 60)
    missing = [g["generation"] for g in grades if g["generation"] not in counted]
    if missing:
        raise ValueError(f"no training metrics for generation {missing[0]} in {metrics}")
    percent = lambda x: round(100 * x, 1)
    return {"generation": [g["generation"] for g in grades],
            "sims": [g["sims"] for g in grades],
            "games": [counted[g["generation"]][0] for g in grades],
            "minutes": [round(counted[g["generation"]][1], 1) for g in grades],
            "value": {b: [percent(g["accuracy"]["search"][b]["value"]) for g in grades] for b in baselines.BAND_NAMES},
            "wins_kept": [percent(g["conversion"]["search"]["win_kept"]) for g in grades],
            "draws_held": [percent(g["conversion"]["search"]["draw_kept"]) for g in grades],
            "error": [g["calibration"]["mse"]["all"] for g in grades]}


def always_draw_error(rows: list[bench.Row]) -> float:
    """Value error of a head that answers 0 for every position: what learning nothing about who wins scores."""
    zero = lambda positions: (np.full((len(positions), WIDTH), 1 / WIDTH), np.zeros(len(positions)))
    return bench.calibration(zero, rows)["mse"]["all"]


def table(baseline_results: list[dict], grades: list[dict]) -> str:
    """Markdown table: the baselines, then the net as each grade has it, value / exact accuracy per band and conversion."""
    bands = list(baselines.BAND_NAMES)
    lines = ["| Player | " + " | ".join(baselines.BAND_NAMES[b] for b in bands) + " | Wins kept | Draws held |",
             "|---|" + "---|" * (len(bands) + 2)]
    rows = [(baselines.AGENTS[r["agent"]], r["accuracy"], r["conversion"]) for r in baseline_results]
    rows += [(f"Trained net, {g['sims']:,} simulations", g["accuracy"]["search"], g["conversion"]["search"]) for g in grades]
    for name, accuracy, conversion in rows:
        cells = [f"{baselines._pct(accuracy[b]['value'])} / {baselines._pct(accuracy[b]['exact'])}" for b in bands]
        cells += [baselines._pct(conversion["win_kept"]), baselines._pct(conversion["draw_kept"])]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def plot(curve: dict, rollout: dict, final: dict | None, zero_error: float, path: Path) -> None:
    """Six panels against games played: the four ply bands, conversion and value error.

    `curve` is series() of the net at the main run's simulation count; `final` is series() of its last
    generation at more simulations, drawn as open markers, or None. Dashed lines are the rollout baseline
    (and, for the error, answering 0).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8), facecolor=baselines.SURFACE)
    games = [g / 1000 for g in curve["games"]]
    for ax in axes.flat:
        ax.set_facecolor(baselines.SURFACE)
        ax.set_axisbelow(True)
        ax.grid(True, axis="y", color=baselines.GRID, linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(baselines.GRID)
        ax.tick_params(colors=baselines.INK_2, labelsize=9)

    final_games = [g / 1000 for g in final["games"]] if final else []

    def draw(ax, ys, color, reference, ends):
        """The curve, its dashed reference, and an open marker for each final result; returns every y drawn."""
        ax.plot(games, ys, color=color, linewidth=2, marker="o", markersize=3.5)
        ax.axhline(reference, color=REF, linewidth=1.3, linestyle=(0, (5, 3)))
        ax.plot(final_games, ends, linestyle="none", marker="o", markersize=8, markerfacecolor=baselines.SURFACE,
                markeredgecolor=color, markeredgewidth=2)
        return ys + [reference] + ends

    ends = lambda key, band=None: [] if not final else (final[key][band] if band else final[key])
    title = lambda ax, text: ax.set_title(text, color=baselines.INK, fontsize=10, loc="left")

    for ax, band in zip(axes.flat, baselines.BAND_NAMES):
        values = draw(ax, curve["value"][band], NET, 100 * rollout["accuracy"][band]["value"], ends("value", band))
        title(ax, f"Plies {baselines.BAND_NAMES[band]}: best outcome kept")
        ax.set_ylim(min(values) - 4, min(max(values) + 4, 101))
    conv, ax = rollout["conversion"], axes[1, 1]
    wins = draw(ax, curve["wins_kept"], NET, 100 * conv["win_kept"], ends("wins_kept"))
    draws = draw(ax, curve["draws_held"], NET_2, 100 * conv["draw_kept"], ends("draws_held"))
    title(ax, "Against the perfect solver")
    ax.set_ylim(min(wins + draws) - 4, min(max(wins + draws) + 4, 101))
    ax.legend(handles=[Line2D([], [], color=NET, linewidth=2, marker="o", markersize=4, label="wins kept"),
                       Line2D([], [], color=NET_2, linewidth=2, marker="o", markersize=4, label="draws held")],
              frameon=False, fontsize=9, labelcolor=baselines.INK, loc="lower right")
    ax = axes[1, 2]
    errors = draw(ax, curve["error"], NET, zero_error, ends("error"))
    title(ax, "Value error (lower is better)")
    ax.set_ylim(min(errors) - 0.05, max(errors) + 0.05)
    ax.text(games[-1], zero_error + 0.015, "always answering 0", color=baselines.INK, fontsize=8.5, ha="right", va="bottom")

    for ax in axes[0]:
        to_minutes = lambda x: np.interp(x, games, curve["minutes"])
        to_games = lambda m: np.interp(m, curve["minutes"], games)
        top = ax.secondary_xaxis("top", functions=(to_minutes, to_games))
        top.tick_params(colors=baselines.INK_2, labelsize=8)
        top.set_xticks([m for m in range(0, int(curve["minutes"][-1]) + 1, 100)])
        for side in ("top", "right", "left", "bottom"):
            top.spines[side].set_visible(False)
        top.set_xlabel("training minutes", color=baselines.INK_2, fontsize=8.5)
    for ax in axes[1]:
        ax.set_xlabel("games played (thousands)", color=baselines.INK_2, fontsize=9)
    for ax in (axes[0, 0], axes[1, 0]):
        ax.set_ylabel("% of benchmark positions", color=baselines.INK_2, fontsize=9)
    axes[1, 1].set_ylabel("% of positions played out", color=baselines.INK_2, fontsize=9)
    axes[1, 2].set_ylabel("mean squared error", color=baselines.INK_2, fontsize=9)

    handles = [Line2D([], [], color=NET, linewidth=2, marker="o", markersize=4, label=f"trained net, {curve['sims'][-1]:,} simulations"),
               Line2D([], [], color=baselines.INK_2, linewidth=1.3, linestyle=(0, (5, 3)), label="pure-rollout baseline")]
    if final:
        handles.insert(1, Line2D([], [], linestyle="none", marker="o", markersize=8, markerfacecolor=baselines.SURFACE,
                                 markeredgecolor=NET, markeredgewidth=2, label=f"final net, {final['sims'][-1]:,} simulations"))
    fig.legend(handles=handles, frameon=False, fontsize=9, labelcolor=baselines.INK, ncol=len(handles),
               loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=baselines.SURFACE)
    plt.close(fig)


def replot(root: Path, name: str, folder: str, compare: list[str], bench_path: str) -> None:
    """Figure and REPORT table from saved grades; grades nothing."""
    root, results = Path(root), Path(root) / "results"
    metrics = results / f"{name}.jsonl"
    grades = load_grades(results / name / folder)
    finals = [load_grades(results / name / c)[-1] for c in compare]
    rollout = json.loads((results / "baselines" / "rollout.json").read_text(encoding="utf-8"))
    zero_error = always_draw_error(bench.load_bench(bench_path))
    plot(series(grades, metrics), rollout, series(finals, metrics) if finals else None, zero_error,
         root / "docs" / "figures" / "learning_curve.png")
    text = table([rollout], [grades[-1], *finals])
    baselines.update_report(root / "REPORT.md", text, BEGIN, END)
    print(text)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--root", default=".", help="folder that holds models/ and results/")
    ap.add_argument("--bench", default=bench.DEFAULT_PATH)
    ap.add_argument("--every", type=int, default=1, help="grade each k-th generation, and the last")
    ap.add_argument("--generations", type=int, nargs="+", help="grade only these generations")
    ap.add_argument("--out", default="eval", help="folder under results/<name>/ for the results")
    ap.add_argument("--replot", action="store_true", help="draw the figure and table from saved grades, grade nothing")
    ap.add_argument("--compare", nargs="*", default=[], help="with --replot: folders of the last generation at more simulations")
    ap.add_argument("--sims", type=int, default=50)
    ap.add_argument("--conversion", type=int, default=200, help="won and drawn positions to play out")
    args = ap.parse_args(argv)
    if args.replot:
        return replot(args.root, args.name, args.out, args.compare, args.bench)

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
    used = {"bench_rows": len(rows), "seed": SEED,
            "bench_sha256": hashlib.sha256(Path(args.bench).read_bytes().replace(b"\r\n", b"\n")).hexdigest()}

    for generation in args.generations or sorted(weights):
        if not args.generations and generation % args.every and generation != max(weights):
            continue
        path = out / f"gen_{generation:03d}.json"
        used_here = {**used, "weights_sha256": hashlib.sha256(weights[generation].read_bytes()).hexdigest()}
        if path.exists():
            done = json.loads(path.read_text(encoding="utf-8"))
            if {k: done[k] for k in settings} != settings:
                raise ValueError(f"{path.name} was graded with other settings; delete {out} to regrade")
            other = [k for k, v in used_here.items() if k in done and done[k] != v]  # older files do not have them
            if other:
                raise ValueError(f"{path.name} was graded with another {', '.join(other)}; delete {out} to regrade")
            continue
        start = time.perf_counter()
        result = {"generation": generation, **settings, **used_here,
                  **grade(load_model(models, weights[generation]), rows, args.sims, args.conversion)}
        result["seconds"] = round(time.perf_counter() - start, 1)
        # swapped in whole: a half-written file would be taken for a finished grade
        train._replace(path, lambda temporary: temporary.write_text(json.dumps(result) + "\n", encoding="utf-8"))
        print(f"generation {generation}: value MSE {result['calibration']['mse']['all']:.3f}, "
              f"wins kept {result['conversion']['search']['win_kept']}, {result['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
