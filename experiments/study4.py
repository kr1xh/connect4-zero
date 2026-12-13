"""Study 4: where is the value head confidently wrong?

    python -m experiments.study4 --name main

The raw value head of three checkpoints of a run is applied to every benchmark position and compared with
the solver's outcome (win 1, draw 0, loss -1 for the side to move). A confident miss is an error of at
least 1.0. Positions are tagged with threat patterns from the board; rows are numbered 1-6 from the
bottom and odd means 1, 3 and 5. Writes docs/figures/study4.png and fills the study4 blocks of REPORT.md.
"""
from c4zero import bench
from c4zero.game import HEIGHT, WIDTH, Position, _aligned

_H1 = HEIGHT + 1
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
