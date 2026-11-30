"""Connect Four position as a pair of bitboards, in Pascal Pons' layout.

Each column takes 7 bits: its 6 cells, bottom first, then an always-empty sentinel bit.
The sentinel stops a shift from carrying one column's stones into the next.
`current` holds the stones of the side to move and `mask` holds every stone.
"""
from dataclasses import dataclass

import numpy as np

WIDTH, HEIGHT = 7, 6
CENTER_ORDER = (3, 2, 4, 1, 5, 0, 6)
CELLS = WIDTH * HEIGHT
_H1 = HEIGHT + 1
_COLUMN_BITS = (1 << HEIGHT) - 1
_PLANE_SHIFTS = (np.arange(WIDTH)[None, :] * _H1 + np.arange(HEIGHT)[:, None]).astype(np.uint64)


def _bottom(col: int) -> int:
    return 1 << (col * _H1)


def _top(col: int) -> int:
    return 1 << (HEIGHT - 1 + col * _H1)


def _column(col: int) -> int:
    return _COLUMN_BITS << (col * _H1)


def _aligned(stones: int) -> bool:
    for shift in (1, _H1, _H1 - 1, _H1 + 1):  # vertical, horizontal, both diagonals
        pairs = stones & (stones >> shift)
        if pairs & (pairs >> (2 * shift)):
            return True
    return False


def _flip(stones: int) -> int:
    return sum(((stones >> (c * _H1)) & 0x7F) << ((WIDTH - 1 - c) * _H1) for c in range(WIDTH))


@dataclass(frozen=True, slots=True)
class Position:
    current: int = 0
    mask: int = 0
    moves: int = 0

    @classmethod
    def from_moves(cls, seq: str) -> "Position":
        """Play a move string such as "4453", columns numbered 1-7 as in Pons' test files."""
        pos = cls()
        for ch in seq:
            if ch not in "1234567":
                raise ValueError(f"bad move {ch!r} in {seq!r}")
            pos = pos.play(int(ch) - 1)
        return pos

    def can_play(self, col: int) -> bool:
        return 0 <= col < WIDTH and not self.mask & _top(col)

    def last_player_won(self) -> bool:
        return _aligned(self.current ^ self.mask)

    def is_draw(self) -> bool:
        return self.moves == CELLS and not self.last_player_won()

    def is_terminal(self) -> bool:
        return self.moves == CELLS or self.last_player_won()

    def legal_moves(self) -> list[int]:
        if self.is_terminal():
            return []
        return [c for c in range(WIDTH) if self.can_play(c)]

    def is_winning_move(self, col: int) -> bool:
        if not self.can_play(col):
            return False
        return _aligned(self.current | ((self.mask + _bottom(col)) & _column(col)))

    def play(self, col: int) -> "Position":
        if self.is_terminal():
            raise ValueError("the game is over")
        if not self.can_play(col):
            raise ValueError(f"column {col + 1} cannot be played")
        return Position(self.current ^ self.mask, self.mask | (self.mask + _bottom(col)), self.moves + 1)

    def key(self) -> int:
        return self.current + self.mask

    def mirror(self) -> "Position":
        return Position(_flip(self.current), _flip(self.mask), self.moves)

    def to_planes(self) -> np.ndarray:
        """(2, 6, 7) float32: side to move, then opponent. Row 0 is the bottom row."""
        boards = np.array([self.current, self.current ^ self.mask], dtype=np.uint64)
        return ((boards[:, None, None] >> _PLANE_SHIFTS) & np.uint64(1)).astype(np.float32)

    def __str__(self) -> str:
        first = self.current if self.moves % 2 == 0 else self.current ^ self.mask
        rows = []
        for r in reversed(range(HEIGHT)):
            cells = []
            for c in range(WIDTH):
                bit = 1 << (c * _H1 + r)
                cells.append("." if not self.mask & bit else "X" if first & bit else "O")
            rows.append("".join(cells))
        return "\n".join(rows)
