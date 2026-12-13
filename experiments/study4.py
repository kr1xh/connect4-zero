"""Study 4: where is the value head confidently wrong?

    python -m experiments.study4 --name main

The raw value head of three checkpoints of a run is applied to every benchmark position and compared with
the solver's outcome (win 1, draw 0, loss -1 for the side to move). A confident miss is an error of at
least 1.0. Positions are tagged with threat patterns from the board; rows are numbered 1-6 from the
bottom and odd means 1, 3 and 5. Writes docs/figures/study4.png and fills the study4 blocks of REPORT.md.
"""
import argparse
from pathlib import Path

import numpy as np

from c4zero import bench
from experiments import baselines, learning_curve
from c4zero.game import HEIGHT, WIDTH, Position, _aligned
from c4zero.net import NetEvaluator

_H1 = HEIGHT + 1
MISS = 1.0  # an error this large is a confident miss
MIN_CELL = 30  # fewer rows than this are shown and not tested
GENERATIONS = (25, 232, 463)  # the checkpoints of study 2
KINDS = ("bands", "outcomes", "patterns", "cross", "speed")
TAGS = ("immediate win", "must block", "mover odd threat", "mover even threat",
        "opponent odd threat", "opponent even threat", "no threat")


def hidden_threats(stones: int, mask: int) -> int:
    """Empty cells that cannot be played yet where adding a stone to `stones` would make four in a row."""
    found = 0
    for col in range(WIDTH):
        height = ((mask >> (col * _H1)) & ((1 << HEIGHT) - 1)).bit_count()
        for row in range(height + 1, HEIGHT):  # the cell at `height` is the one that can be played now
            bit = 1 << (col * _H1 + row)
            if _aligned(stones | bit):
                found |= bit
    return found


def _parity(cells: int) -> tuple[bool, bool]:
    """(any cell on an odd row, any cell on an even row); row numbers count from 1 at the bottom."""
    odd = even = False
    for col in range(WIDTH):
        for row in range(HEIGHT):
            if cells >> (col * _H1 + row) & 1:
                odd |= row % 2 == 0
                even |= row % 2 == 1
    return odd, even


def position_tags(pos: Position, immediate_win: bool, must_block: bool) -> list[str]:
    mover_odd, mover_even = _parity(hidden_threats(pos.current, pos.mask))
    other_odd, other_even = _parity(hidden_threats(pos.current ^ pos.mask, pos.mask))
    found = [name for name, on in zip(TAGS, (immediate_win, must_block, mover_odd, mover_even, other_odd, other_even)) if on]
    return found or ["no threat"]


def tags(row: bench.Row) -> list[str]:
    return position_tags(Position.from_moves(row.moves), row.immediate_win, row.must_block)


def make_record(row: bench.Row, value: float) -> dict:
    truth = bench._outcome(bench._best(row))
    error = abs(value - truth)
    return {"band": bench.band_of(row.ply), "tags": tags(row), "value": float(value), "truth": truth,
            "error": float(error), "miss": bool(error >= MISS), "score": bench._best(row), "ply": row.ply}


def evaluate(model, rows: list[bench.Row]) -> list[dict]:
    _, values = NetEvaluator(model)([Position.from_moves(r.moves) for r in rows])
    return [make_record(r, v) for r, v in zip(rows, values)]


def stats(records: list[dict]) -> dict:
    if not records:
        return {"n": 0, "mse": None, "miss": None}
    return {"n": len(records), "mse": float(np.mean([r["error"] ** 2 for r in records])),
            "miss": float(np.mean([r["miss"] for r in records]))}


def verdict(cell: dict, overall: dict) -> str:
    """"higher" or "lower" when the cell's miss rate is more than 2 standard errors from the overall rate."""
    if cell["n"] < MIN_CELL:
        return "untested"
    p = overall["miss"]
    if not 0 < p < 1:
        return "n/a"
    gap = cell["miss"] - p
    limit = 2 * (p * (1 - p) / cell["n"]) ** 0.5
    return "higher" if gap > limit else "lower" if gap < -limit else ""


def _mse(s: dict) -> str:
    return "–" if s["mse"] is None else f"{s['mse']:.3f}"


def _share(s: dict) -> str:
    return "–" if s["miss"] is None else f"{100 * s['miss']:.1f}"


def _table(header: list[str], lines: list[list[str]]) -> str:
    rows = [header, ["---"] * len(header), *lines]
    return "\n".join("| " + " | ".join(row) + " |" for row in rows) + "\n"


def band_table(by_generation: dict[int, list[dict]]) -> str:
    """Per checkpoint and ply band: mean squared error / share of confident misses in %."""
    bands = list(baselines.BAND_NAMES)
    lines = []
    for generation, records in by_generation.items():
        cells = [stats([r for r in records if r["band"] == b]) for b in bands] + [stats(records)]
        lines.append([f"Generation {generation}", *("–" if c["n"] == 0 else f"{_mse(c)} / {_share(c)}" for c in cells)])
    return _table(["Checkpoint", *baselines.BAND_NAMES.values(), "All"], lines)


def outcome_table(by_generation: dict[int, list[dict]]) -> str:
    """Per checkpoint and true outcome of the position: mean squared error / share of confident misses in %."""
    lines = []
    for generation, records in by_generation.items():
        cells = []
        for truth in (1, 0, -1):
            cell = stats([r for r in records if r["truth"] == truth])
            cells.append("–" if cell["n"] == 0 else f"{_mse(cell)} / {'–' if truth == 0 else _share(cell)}")  # a draw cannot be a miss
        lines.append([f"Generation {generation}", *cells])
    return _table(["Checkpoint", "Won", "Drawn", "Lost"], lines)


def pattern_table(records: list[dict]) -> str:
    """Per tag: the outcome mix of its rows, its miss rate, the rate that mix alone would give, and two verdicts."""
    overall = stats(records)
    rate = {1: stats([r for r in records if r["truth"] == 1])["miss"] or 0.0, 0: 0.0,
            -1: stats([r for r in records if r["truth"] == -1])["miss"] or 0.0}
    words = {"untested": f"n < {MIN_CELL}", "n/a": "–", "": "level"}

    def row(name: str, chosen: list[dict], judged: bool) -> list[str]:
        cell = stats(chosen)
        if not chosen:
            return [name, "0", "–", "–", "–", "–", "–", words["untested"], words["untested"]]
        expected = float(np.mean([rate[r["truth"]] for r in chosen]))
        won, lost = (100 * sum(r["truth"] == t for r in chosen) / len(chosen) for t in (1, -1))
        said = [verdict(cell, overall), verdict(cell, {"miss": expected})] if judged else ["n/a", "n/a"]
        return [name, str(cell["n"]), f"{won:.1f}", f"{lost:.1f}", _mse(cell), _share(cell), f"{100 * expected:.1f}",
                *(words.get(v, v) for v in said)]

    lines = [row("All rows", records, False)] + [row(tag, [r for r in records if tag in r["tags"]], True) for tag in TAGS]
    return _table(["Pattern", "Rows", "Won %", "Lost %", "MSE", "Confident misses %", "Expected from outcome mix %",
                   "Against all", "Against expected"], lines)


def cross_table(records: list[dict]) -> str:
    """Share of confident misses in %, with the number of rows, per pattern and ply band."""
    lines = []
    for tag in TAGS:
        cells = []
        for band in baselines.BAND_NAMES:
            cell = stats([r for r in records if tag in r["tags"] and r["band"] == band])
            cells.append(f"{_share(cell) if cell['n'] >= MIN_CELL else '–'} ({cell['n']})")
        lines.append([tag, *cells])
    return _table(["Pattern", *baselines.BAND_NAMES.values()], lines)


def speed_table(records: list[dict]) -> str:
    """Mean value of fast minus slow wins (and losses), compared inside one ply.

    A solver score is 22 minus the winner's stone count at the end, so its size tells the move number at which
    the game ends, not the moves left. Inside one ply a larger score is a faster end. Fast is above the median
    size of the score in that ply, slow is below; plies are weighted by nf*ns/(nf+ns); plies with under 2 rows
    on a side are skipped.
    """
    lines = []
    for name, truth in (("win", 1), ("loss", -1)):
        for band, label in baselines.BAND_NAMES.items():
            diffs, weights, variances, n_fast, n_slow = [], [], [], 0, 0
            chosen = [r for r in records if r["truth"] == truth and r["band"] == band]
            for ply in sorted({r["ply"] for r in chosen}):
                here = [r for r in chosen if r["ply"] == ply]
                median = float(np.median([abs(r["score"]) for r in here]))
                fast = [r["value"] for r in here if abs(r["score"]) > median]
                slow = [r["value"] for r in here if abs(r["score"]) < median]
                if len(fast) < 2 or len(slow) < 2:
                    continue
                diffs.append(np.mean(fast) - np.mean(slow))
                weights.append(len(fast) * len(slow) / (len(fast) + len(slow)))
                variances.append(np.var(fast, ddof=1) / len(fast) + np.var(slow, ddof=1) / len(slow))
                n_fast += len(fast)
                n_slow += len(slow)
            if diffs:
                w = np.array(weights)
                error = float(np.sqrt((w ** 2 * np.array(variances)).sum()) / w.sum())
                lines.append([name, label, str(n_fast), str(n_slow), f"{np.average(diffs, weights=w):.3f} ± {error:.3f}"])
    return _table(["Outcome", "Band", "Fast n", "Slow n", "Difference, fast minus slow"], lines)


def _style(ax) -> None:
    ax.set_facecolor(baselines.SURFACE)
    ax.set_axisbelow(True)
    ax.grid(True, color=baselines.GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(baselines.GRID)
    ax.tick_params(colors=baselines.INK_2, labelsize=9)


def plot(by_generation: dict[int, list[dict]], calibration: dict[int, list[dict]], path: Path) -> None:
    """Misses by ply band, the reliability curve, and misses by threat pattern for the last checkpoint."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(15, 5), facecolor=baselines.SURFACE,
                                               gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for ax in (left, middle, right):
        _style(ax)
    colors = dict(zip(by_generation, baselines.COLORS))
    bands = list(baselines.BAND_NAMES)
    for generation, records in by_generation.items():
        shares = [stats([r for r in records if r["band"] == b])["miss"] for b in bands]
        points = [(i, 100 * s) for i, s in enumerate(shares) if s is not None]
        left.plot(*zip(*points), color=colors[generation], linewidth=2, marker="o", markersize=4)
        table = [row for row in calibration[generation] if row["n"]]
        middle.plot([row["predicted"] for row in table], [row["outcome"] for row in table], color=colors[generation],
                    linewidth=2, marker="o", markersize=4)
    left.set_xticks(range(len(bands)), list(baselines.BAND_NAMES.values()))
    left.set_xlabel("plies played", color=baselines.INK_2, fontsize=9)
    left.set_ylabel("confident misses, % of positions", color=baselines.INK_2, fontsize=9)
    left.set_title("By ply band", color=baselines.INK, fontsize=10, loc="left")
    middle.plot([-1, 1], [-1, 1], color=baselines.INK_2, linewidth=1.3, linestyle=(0, (5, 3)))
    middle.set_xlabel("mean predicted value", color=baselines.INK_2, fontsize=9)
    middle.set_ylabel("mean true outcome", color=baselines.INK_2, fontsize=9)
    middle.set_title("Reliability", color=baselines.INK, fontsize=10, loc="left")
    last = list(by_generation)[-1]
    records = by_generation[last]
    overall = stats(records)
    labels = []
    for i, tag in enumerate(TAGS):
        cell = stats([r for r in records if tag in r["tags"]])
        labels.append(f"{tag} (n={cell['n']})")
        if cell["n"]:
            right.plot(100 * cell["miss"], i, "o", color=colors[last], markersize=7,
                       markerfacecolor=colors[last] if cell["n"] >= MIN_CELL else baselines.SURFACE)
    right.axvline(100 * overall["miss"], color=baselines.INK_2, linewidth=1.3, linestyle=(0, (5, 3)))
    right.set_yticks(range(len(TAGS)), labels)
    right.invert_yaxis()
    right.set_xlabel("confident misses, % of positions", color=baselines.INK_2, fontsize=9)
    right.set_title(f"By threat pattern, generation {last}", color=baselines.INK, fontsize=10, loc="left")
    handles = [Line2D([], [], color=c, linewidth=2, marker="o", markersize=4, label=f"generation {g}") for g, c in colors.items()]
    handles.append(Line2D([], [], color=baselines.INK_2, linewidth=1.3, linestyle=(0, (5, 3)), label="perfect calibration / all positions"))
    fig.legend(handles=handles, frameon=False, fontsize=9, labelcolor=baselines.INK, ncol=len(handles),
               loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=baselines.SURFACE)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="main")
    ap.add_argument("--root", default=".")
    ap.add_argument("--generations", type=int, nargs="+", default=list(GENERATIONS))
    ap.add_argument("--bench", default=bench.DEFAULT_PATH)
    args = ap.parse_args(argv)
    root = Path(args.root)
    report = (root / "REPORT.md").read_text(encoding="utf-8")
    for kind in KINDS:  # refuse before computing or writing anything
        if f"<!-- study4-{kind}:begin -->" not in report or f"<!-- study4-{kind}:end -->" not in report:
            raise ValueError(f"REPORT.md has no study4-{kind} block")
    models = root / "models" / args.name
    rows = bench.load_bench(args.bench)
    by_generation, calibration = {}, {}
    for generation in args.generations:
        model = learning_curve.load_model(models, models / f"gen_{generation:03d}.pt")
        by_generation[generation] = evaluate(model, rows)
        calibration[generation] = bench.calibration(NetEvaluator(model), rows)["bins"]
    last = by_generation[args.generations[-1]]
    texts = {"bands": band_table(by_generation), "outcomes": outcome_table(by_generation), "patterns": pattern_table(last), "cross": cross_table(last),
             "speed": speed_table(last)}
    plot(by_generation, calibration, root / "docs" / "figures" / "study4.png")
    for kind in KINDS:
        baselines.update_report(root / "REPORT.md", texts[kind], f"<!-- study4-{kind}:begin -->", f"<!-- study4-{kind}:end -->")


if __name__ == "__main__":
    main()
