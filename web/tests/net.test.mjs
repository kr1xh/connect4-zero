import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { Net } from "../js/net.js";

const load = () => JSON.parse(readFileSync(new URL("../weights/main.json", import.meta.url), "utf8"));

test("the shipped weights load", () => {
  assert.doesNotThrow(() => new Net(load()));
});

test("an unknown version is refused", () => {
  const weights = load();
  weights.version = 2;
  assert.throws(() => new Net(weights), /version/);
});

test("a truncated weight array is refused and names the layer", () => {
  const weights = load();
  weights.blocks[0].conv1.w = weights.blocks[0].conv1.w.slice(0, -1);
  assert.throws(() => new Net(weights), /blocks\[0\]\.conv1/);
});

test("a layer with the wrong shape is refused", () => {
  const weights = load();
  weights.policy.fc.shape = [7, 42];
  assert.throws(() => new Net(weights), /policy\.fc/);
});

test("a missing layer is refused", () => {
  const weights = load();
  delete weights.value.fc2;
  assert.throws(() => new Net(weights), /value\.fc2/);
});
