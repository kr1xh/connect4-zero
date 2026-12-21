// Runs the browser code on a fixture written by tests/test_web_parity.py and prints where it differs.
import { readFileSync } from "node:fs";
import { Position } from "../js/game.js";
import { Net } from "../js/net.js";
import { runMcts, selectMove } from "../js/mcts.js";

const fixture = JSON.parse(readFileSync(process.argv[2], "utf8"));
const fromDigits = (s) => Position.fromMoves(s);
const out = {};

if (fixture.net) {
  const net = new Net(JSON.parse(readFileSync(fixture.weights, "utf8")));
  let worst = 0;
  for (const c of fixture.net) {
    const { logits, value } = net.forward(fromDigits(c.moves).toPlanes());
    worst = Math.max(worst, Math.abs(value - c.value), ...c.logits.map((x, i) => Math.abs(x - logits[i])));
  }
  out.netCases = fixture.net.length;
  out.netMaxError = worst;
}

// Priors and values from the position key by integer arithmetic only, as in the Python test.
function stub(pos) {
  const k = pos.key();
  const raw = Array.from({ length: 7 }, (_, c) => ((k % 1009) + 13 * c + 5 * c * c) % 11 + 1);
  const total = raw.reduce((a, b) => a + b, 0);
  return { priors: raw.map((x) => x / total), value: ((k % 2003) - 1001) / 1001 };
}

if (fixture.search) {
  out.searchCases = fixture.search.length;
  out.searchBad = fixture.search.filter((c) => {
    const visits = runMcts(fromDigits(c.moves), stub, c.sims);
    return visits.some((v, i) => v !== c.visits[i]) || selectMove(visits) !== c.move;
  }).map((c) => c.moves);
}

if (fixture.rules) {
  const same = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
  out.rulesCases = fixture.rules.length;
  out.rulesBad = fixture.rules.filter((c) => {
    const pos = fromDigits(c.moves);
    return !(same(pos.legalMoves(), c.legal) && pos.isTerminal() === c.terminal && pos.lastPlayerWon() === c.won
      && pos.isDraw() === c.draw && pos.moves === c.count && same(Array.from(pos.toPlanes()), c.planes));
  }).map((c) => c.moves);
}

if (fixture.moves) {
  out.moveCases = fixture.moves.length;
  out.moveBad = fixture.moves.filter((c) => selectMove(c.visits) !== c.move).length;
}

if (fixture.finished) {
  out.finishedRefused = fixture.finished.filter((s) => {
    try { runMcts(fromDigits(s), stub, 5); return false; } catch (e) { return /not finished/.test(e.message); }
  }).length;
}

console.log(JSON.stringify(out));
