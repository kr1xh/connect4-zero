// One game between the human and the net: whose turn it is, how it ended, and undo.
import { Position } from "./game.js";

export class Session {
  constructor(humanFirst = true) {
    this.humanFirst = humanFirst;
    this.moves = [];
    this.position = new Position();
    this.thoughts = new Map(); // ply index -> what the net thought before making that move
  }

  // the cell label (1 or 2) of the human's stones in Position.cells
  get humanPlayer() { return this.humanFirst ? 1 : 2; }

  isHumanPly(index) { return (index % 2 === 0) === this.humanFirst; }

  get turn() {
    if (this.position.isTerminal()) return null;
    return this.isHumanPly(this.moves.length) ? "human" : "net";
  }

  get result() {
    const last = this.moves.length - 1;
    if (this.position.lastPlayerWon()) {
      return { winner: this.isHumanPly(last) ? "human" : "net", line: this.position.winningLine() };
    }
    return this.position.isDraw() ? { winner: "draw", line: [] } : null;
  }

  // Plays col for whoever is to move; a thought is kept with the net's moves.
  play(col, thought = null) {
    const next = this.position.play(col);
    if (thought) this.thoughts.set(this.moves.length, thought);
    this.moves.push(col);
    this.position = next;
  }

  // Takes back the last move when the net could not answer it, so the human can play it again.
  retract() {
    if (this.moves.length === 0) return;
    this.moves.pop();
    this.position = this.moves.reduce((pos, col) => pos.play(col), new Position());
  }

  get lastThought() {
    const indices = [...this.thoughts.keys()];
    return indices.length ? this.thoughts.get(Math.max(...indices)) : null;
  }

  // The length to go back to: the human's last decision, which is before the net's reply and the human
  // move ahead of it, or before the human's move alone when it ended the game. Null if there is none.
  get undoTarget() {
    const length = this.moves.length;
    if (length === 0 || this.turn === "net") return null;
    const target = this.isHumanPly(length - 1) ? length - 1 : length - 2;
    return target < 0 ? null : target;
  }

  get canUndo() { return this.undoTarget !== null; }

  // Returns how many moves were taken back (0 if there is nothing to undo).
  undo() {
    const target = this.undoTarget;
    if (target === null) return 0;
    const length = this.moves.length;
    this.moves.length = target;
    this.position = this.moves.reduce((pos, col) => pos.play(col), new Position());
    for (const index of [...this.thoughts.keys()]) if (index >= target) this.thoughts.delete(index);
    return length - target;
  }
}
