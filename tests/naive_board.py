"""A deliberately plain 6x7 grid, used as the reference the bitboard is checked against."""

ROWS, COLS = 6, 7


class NaiveBoard:
    def __init__(self):
        self.grid = [[0] * COLS for _ in range(ROWS)]  # grid[row][col], row 0 is the bottom
        self.heights = [0] * COLS
        self.moves = 0
        self.winner = 0  # 0 none, 1 first player, 2 second player

    def to_move(self) -> int:
        return 1 if self.moves % 2 == 0 else 2

    def legal(self) -> list[int]:
        if self.winner:
            return []
        return [c for c in range(COLS) if self.heights[c] < ROWS]

    def would_win(self, col: int) -> bool:
        row, player = self.heights[col], self.to_move()
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            run = 1
            for sign in (1, -1):
                r, c = row + sign * dr, col + sign * dc
                while 0 <= r < ROWS and 0 <= c < COLS and self.grid[r][c] == player:
                    run += 1
                    r, c = r + sign * dr, c + sign * dc
            if run >= 4:
                return True
        return False

    def play(self, col: int) -> None:
        won = self.would_win(col)
        self.grid[self.heights[col]][col] = self.to_move()
        if won:
            self.winner = self.to_move()
        self.heights[col] += 1
        self.moves += 1

    def is_draw(self) -> bool:
        return self.moves == ROWS * COLS and not self.winner

    def planes(self) -> list[list[list[float]]]:
        me = self.to_move()
        return [[[1.0 if self.grid[r][c] == who else 0.0 for c in range(COLS)] for r in range(ROWS)]
                for who in (me, 3 - me)]
