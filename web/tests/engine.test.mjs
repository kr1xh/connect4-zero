import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { Net } from "../js/net.js";
import { Position } from "../js/game.js";
import { think } from "../js/engine.js";

const net = new Net(JSON.parse(readFileSync(new URL("../weights/main.json", import.meta.url), "utf8")));
const sum = (xs) => xs.reduce((a, b) => a + b, 0);

test("takes a win it can take at once", () => {
  // the first player holds three stones in the bottom row and is to move: column 4 wins
  assert.equal(think(net, Position.fromMoves("112233"), 100).move, 3);
});

test("blocks a win the opponent threatens", () => {
  // the first player threatens the bottom row; the second player must take column 4
  assert.equal(think(net, Position.fromMoves("11223"), 100).move, 3);
});

test("the visits add up to the simulations and the move is the most visited column", () => {
  const out = think(net, Position.fromMoves("4453"), 50);
  assert.equal(sum(out.visits), 50);
  assert.equal(out.visits[out.move], Math.max(...out.visits));
});

test("priors are a distribution over the legal columns only", () => {
  const full = Position.fromMoves("111111"); // column 1 is full
  const { priors } = think(net, full, 10);
  assert.equal(priors[0], 0);
  assert.ok(Math.abs(sum(priors) - 1) < 1e-12);
});

test("zero simulations only evaluates the position", () => {
  const out = think(net, Position.fromMoves("4"), 0);
  assert.equal(out.move, null);
  assert.equal(out.visits, null);
  assert.ok(out.value > -1 && out.value < 1);
  assert.ok(Math.abs(sum(out.priors) - 1) < 1e-12);
});

test("a position the mover wins at once is valued above zero", () => {
  assert.ok(think(net, Position.fromMoves("112233"), 0).value > 0);
});

test("a finished game is refused", () => {
  assert.throws(() => think(net, Position.fromMoves("1212121"), 10), /finished/);
});

test("100 simulations take well under two seconds", () => {
  const start = performance.now();
  think(net, Position.fromMoves("4453"), 100);
  assert.ok(performance.now() - start < 2000);
});

test("a finished game is refused even when only evaluating", () => {
  assert.throws(() => think(net, Position.fromMoves("1212121"), 0), /finished/);
});

test("a search reports the same root value as evaluating alone", () => {
  const position = Position.fromMoves("112233");
  const evaluated = think(net, position, 0);
  const searched = think(net, position, 50);
  assert.equal(searched.value, evaluated.value);
  assert.ok(searched.value > 0);
});
