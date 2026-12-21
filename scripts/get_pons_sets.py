"""Download Pascal Pons' solver test sets into data/pons/ (not committed).

Each line is a move string (columns 1-7) and the exact score of that position.
    python scripts/get_pons_sets.py              # all six sets
    python scripts/get_pons_sets.py --only L3_R1 # one set
"""
import argparse
import hashlib
import urllib.request
from pathlib import Path

BASE = "http://blog.gamesolver.org/data/Test_"
SETS = ("L3_R1", "L2_R1", "L2_R2", "L1_R1", "L1_R2", "L1_R3")  # end-easy .. begin-hard
OUT = Path(__file__).resolve().parent.parent / "data" / "pons"
# The site only offers plain HTTP, so each set is pinned by the sha256 of the text written below (LF line ends).
# Taken from the sets the solver matches (all of L3_R1, samples of the rest).
SHA256 = {
    "L3_R1": "fae47639d993cc91f074d0b642a5f2bb251d31b15cea9df496d672c01fb2efec",
    "L2_R1": "52b9ee96ab6e92fd755ca4c545792c07c548a5a994fd32beec2775939d071b3c",
    "L2_R2": "a0bb9983650ad5b6c6080da47c31065f6efa11bfadf2e1149af1619d7d65b745",
    "L1_R1": "003b7f5cc2b9b2d07ee2663cf92dfe99a50d7f4f57c556b6f35048e1bfaedb68",
    "L1_R2": "ba3df3282804270661239d0fc357761a5c7cc31bbd581f3c502222abffa31113",
    "L1_R3": "7b6eb6c7c9e7342f8065188cac01a25df2413a5b77de062cf14a4a8b237b140a",
}


def check(name: str, text: str) -> None:
    if hashlib.sha256(text.encode("ascii")).hexdigest() != SHA256[name]:
        raise SystemExit(f"Test_{name} does not match its pinned sha256, so it was not written")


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
        text = "".join(f"{m} {s}\n" for m, s in rows)
        check(name, text)
        target.write_text(text)
        print(f"wrote {target} ({len(rows)} positions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
