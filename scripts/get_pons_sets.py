"""Download Pascal Pons' solver test sets into data/pons/ (not committed).

Each line is a move string (columns 1-7) and the exact score of that position.
    python scripts/get_pons_sets.py              # all six sets
    python scripts/get_pons_sets.py --only L3_R1 # one set
"""
import argparse
import urllib.request
from pathlib import Path

BASE = "http://blog.gamesolver.org/data/Test_"
SETS = ("L3_R1", "L2_R1", "L2_R2", "L1_R1", "L1_R2", "L1_R3")  # end-easy .. begin-hard
OUT = Path(__file__).resolve().parent.parent / "data" / "pons"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=SETS, action="append", help="download just this set (repeatable)")
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.only or SETS:
        target = OUT / f"Test_{name}"
        if target.exists():
            print(f"have {target}")
            continue
        with urllib.request.urlopen(BASE + name, timeout=60) as response:
            text = response.read().decode("ascii")
        rows = [line.split() for line in text.splitlines() if line.strip()]
        if not rows or any(len(r) != 2 or not r[0].isdigit() or not r[1].lstrip("-").isdigit() for r in rows):
            raise SystemExit(f"{BASE + name} did not look like '<moves> <score>' lines")
        target.write_text("".join(f"{m} {s}\n" for m, s in rows))
        print(f"wrote {target} ({len(rows)} positions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
