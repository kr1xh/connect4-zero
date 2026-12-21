import test from "node:test";
import assert from "node:assert/strict";
import { Session } from "../js/session.js";

const play = (s, ...cols) => cols.forEach((c) => s.play(c));

test("the first player moves first, and the turn alternates", () => {
  const s = new Session(true);
  assert.equal(s.turn, "human");
  s.play(3);
  assert.equal(s.turn, "net");
  s.play(2);
  assert.equal(s.turn, "human");
  assert.deepEqual(s.moves, [3, 2]);
});

test("playing second means the net opens", () => {
  const s = new Session(false);
  assert.equal(s.turn, "net");
  assert.equal(s.humanPlayer, 2);
  assert.equal(new Session(true).humanPlayer, 1);
});

test("an illegal or out-of-turn move is refused and changes nothing", () => {
  const s = new Session(true);
  play(s, 0, 0, 0, 0, 0, 0);
  assert.throws(() => s.play(0), /cannot be played/);
  assert.equal(s.moves.length, 6);
});

test("a win is reported for whoever made it, with its four cells", () => {
  const s = new Session(true); // the human holds the bottom row, the net stacks on column 1
  play(s, 0, 6, 1, 6, 2, 6, 3);
  assert.equal(s.turn, null);
  assert.equal(s.result.winner, "human");
  assert.deepEqual([...s.result.line].sort((a, b) => a - b), [0, 1, 2, 3]);
  const t = new Session(false); // the net opens and the human, second, wins the same way
  play(t, 6, 0, 6, 1, 6, 2, 5, 3);
  assert.equal(t.result.winner, "human");
  const u = new Session(false);
  play(u, 0, 6, 1, 6, 2, 5, 3);
  assert.equal(u.result.winner, "net");
});

test("a full board without a four is a draw", () => {
  const s = new Session(true);
  play(s, ...[1, 4, 6, 6, 6, 0, 2, 0, 3, 6, 3, 3, 5, 3, 6, 1, 0, 3, 0, 4, 3, 5, 0, 6, 5, 2, 2, 5, 1, 2, 2, 0, 2, 5, 4, 5, 4, 4, 4, 1, 1, 1]);
  assert.equal(s.moves.length, 42);
  assert.equal(s.turn, null);
  assert.equal(s.result.winner, "draw");
  assert.deepEqual(s.result.line, []);
});

test("undo takes back the net's reply and the human's move", () => {
  const s = new Session(true);
  play(s, 3, 2, 4, 1);
  assert.equal(s.undo(), 2);
  assert.deepEqual(s.moves, [3, 2]);
  assert.equal(s.turn, "human");
});

test("undo after the human's winning move takes back just that move", () => {
  const s = new Session(true);
  play(s, 0, 6, 1, 6, 2, 6, 3);
  assert.equal(s.undo(), 1);
  assert.equal(s.turn, "human");
  assert.equal(s.result, null);
});

test("undo cannot take back the net's opening move", () => {
  const s = new Session(false);
  s.play(3);
  assert.equal(s.undo(), 0);
  assert.deepEqual(s.moves, [3]);
  s.play(2);
  s.play(4);
  assert.equal(s.undo(), 2);
  assert.deepEqual(s.moves, [3]);
});

test("undo while the net is to move does nothing", () => {
  const s = new Session(true);
  s.play(3);
  assert.equal(s.undo(), 0);
  assert.deepEqual(s.moves, [3]);
});

test("each net move keeps what the net thought, and undo drops it with the move", () => {
  const s = new Session(true);
  s.play(3);
  s.play(2, { value: 0.1 });
  s.play(4);
  s.play(1, { value: -0.2 });
  assert.equal(s.lastThought.value, -0.2);
  s.undo();
  assert.equal(s.lastThought.value, 0.1);
  s.undo();
  assert.equal(s.lastThought, null);
});

test("canUndo says whether undo would take anything back", () => {
  const s = new Session(false);
  assert.equal(s.canUndo, false); // empty board, the net is to open
  s.play(3);
  assert.equal(s.canUndo, false); // only the net's opening so far
  s.play(2);
  assert.equal(s.canUndo, false); // the net is to move
  s.play(4);
  assert.equal(s.canUndo, true);
  assert.equal(s.undo(), 2);
  assert.equal(s.canUndo, false);
});

test("retract takes back the human's move when the net could not answer it", () => {
  const s = new Session(true);
  play(s, 3, 2, 4);
  assert.equal(s.turn, "net");
  s.retract();
  assert.deepEqual(s.moves, [3, 2]);
  assert.equal(s.turn, "human");
  assert.equal(s.position.canPlay(4), true);
});

test("retract with no moves played changes nothing", () => {
  const s = new Session(false);
  s.retract();
  assert.deepEqual(s.moves, []);
  assert.equal(s.turn, "net");
});
