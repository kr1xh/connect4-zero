// Connect Four rules, a port of src/c4zero/game.py. Cells are stored row by row, row 0 at the bottom.
export const WIDTH = 7;
export const HEIGHT = 6;
export const CELLS = WIDTH * HEIGHT;
const LINES = [[1, 0], [0, 1], [1, 1], [1, -1]];

export class Position {
  // cells hold 0 (empty), 1 (first player) or 2 (second player); last is the cell of the latest stone
  constructor(cells = new Uint8Array(CELLS), heights = new Uint8Array(WIDTH), moves = 0, won = false, last = -1) {
    Object.assign(this, { cells, heights, moves, won, last });
  }

  static fromMoves(text) {
    let pos = new Position();
    for (const ch of text) {
      if (!"1234567".includes(ch)) throw new Error(`bad move ${ch} in ${text}`);
      pos = pos.play(Number(ch) - 1);
    }
    return pos;
  }

  get mover() { return this.moves % 2 === 0 ? 1 : 2; }

  canPlay(col) { return Number.isInteger(col) && col >= 0 && col < WIDTH && this.heights[col] < HEIGHT; }

  lastPlayerWon() { return this.won; }

  isDraw() { return this.moves === CELLS && !this.won; }

  isTerminal() { return this.moves === CELLS || this.won; }

  legalMoves() {
    if (this.isTerminal()) return [];
    return [...Array(WIDTH).keys()].filter((c) => this.canPlay(c));
  }

  play(col) {
    if (this.isTerminal()) throw new Error("the game is over");
    if (!this.canPlay(col)) throw new Error(`column ${col + 1} cannot be played`);
    const cells = this.cells.slice();
    const heights = this.heights.slice();
    const row = heights[col]++;
    const player = this.mover;
    cells[row * WIDTH + col] = player;
    return new Position(cells, heights, this.moves + 1, makesFour(cells, row, col, player), row * WIDTH + col);
  }

  // The four cells of the winning line through the latest stone, or an empty list.
  winningLine() {
    if (!this.won) return [];
    const row = Math.floor(this.last / WIDTH);
    const col = this.last % WIDTH;
    return lineThrough(this.cells, row, col, this.cells[this.last]);
  }

  // Two 6 x 7 planes, the side to move first, as in Position.to_planes().
  toPlanes() {
    const planes = new Float64Array(2 * CELLS);
    const me = this.mover;
    for (let i = 0; i < CELLS; i++) {
      if (this.cells[i] === me) planes[i] = 1;
      else if (this.cells[i] !== 0) planes[CELLS + i] = 1;
    }
    return planes;
  }

  // The same number as Position.key() in Python: bit col * 7 + row, mover's stones plus all stones.
  key() {
    let current = 0;
    let mask = 0;
    for (let col = 0; col < WIDTH; col++) {
      for (let row = 0; row < this.heights[col]; row++) {
        const bit = 2 ** (col * (HEIGHT + 1) + row);
        mask += bit;
        if (this.cells[row * WIDTH + col] === this.mover) current += bit;
      }
    }
    return current + mask;
  }
}

function lineThrough(cells, row, col, player) {
  for (const [dr, dc] of LINES) {
    const line = [[row, col]];
    for (const sign of [1, -1]) {
      let r = row + sign * dr;
      let c = col + sign * dc;
      while (r >= 0 && r < HEIGHT && c >= 0 && c < WIDTH && cells[r * WIDTH + c] === player) {
        line.push([r, c]);
        r += sign * dr;
        c += sign * dc;
      }
    }
    if (line.length >= 4) return line.map(([r, c]) => r * WIDTH + c);
  }
  return [];
}

const makesFour = (cells, row, col, player) => lineThrough(cells, row, col, player).length >= 4;
