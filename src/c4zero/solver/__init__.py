"""Python side of the C++ solver, loaded with ctypes on first use.

Scores follow Pascal Pons' convention: a win with the player's k-th stone is 22 - k, a loss
the negation, a draw 0. Build the library with `python -m c4zero.build_solver`.
"""
import ctypes
import sys
from pathlib import Path

from c4zero.game import WIDTH, Position

LIB_PATH = Path(__file__).resolve().parent / "_lib" / (
    "libc4solver.dll" if sys.platform == "win32" else "libc4solver.so")
_ILLEGAL = -1000
_lib = None


def _load() -> ctypes.CDLL:
    global _lib
    if _lib is None:
        if not LIB_PATH.exists():
            raise RuntimeError(f"solver library not found at {LIB_PATH}; run python -m c4zero.build_solver")
        lib = ctypes.CDLL(str(LIB_PATH))
        args = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int]
        lib.c4_solve.argtypes, lib.c4_solve.restype = args, ctypes.c_int
        lib.c4_move_scores.argtypes = args + [ctypes.POINTER(ctypes.c_int)]
        lib.c4_move_scores.restype = None
        lib.c4_reset.argtypes, lib.c4_reset.restype = [], None
        lib.c4_nodes.argtypes, lib.c4_nodes.restype = [], ctypes.c_ulonglong
        _lib = lib
    return _lib


def _check(pos: Position) -> None:
    if pos.is_terminal():
        raise ValueError("the game is already over")


def solve(pos: Position) -> int:
    """Exact score for the side to move."""
    _check(pos)
    return _load().c4_solve(pos.current, pos.mask, pos.moves)


def move_scores(pos: Position) -> list[int | None]:
    """Exact score of each column for the side to move; None where the column is full."""
    _check(pos)
    out = (ctypes.c_int * WIDTH)()
    _load().c4_move_scores(pos.current, pos.mask, pos.moves, out)
    return [None if s == _ILLEGAL else s for s in out]


def best_moves(pos: Position) -> list[int]:
    """The columns that keep the best score, ascending."""
    scores = move_scores(pos)
    top = max(s for s in scores if s is not None)
    return [c for c, s in enumerate(scores) if s == top]


def reset() -> None:
    """Clear the transposition table and the node counter."""
    _load().c4_reset()


def nodes() -> int:
    """Positions searched since the last reset."""
    return _load().c4_nodes()
