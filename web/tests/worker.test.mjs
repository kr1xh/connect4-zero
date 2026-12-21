import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const weights = readFileSync(new URL("../weights/main.json", import.meta.url), "utf8");
const replies = [];
let fetches = 0;
globalThis.self = { postMessage: (message) => replies.push(message) };
// the first download fails, as a dropped connection would, and later ones succeed
const failLater = () => new Promise((resolve) => setTimeout(() => resolve({ ok: false, status: 500 }), 20));
globalThis.fetch = async () => (++fetches === 1 ? failLater() : { ok: true, json: async () => JSON.parse(weights) });
await import("../js/worker.js");
const ask = async (id, moves, sims = 0) => { await self.onmessage({ data: { id, moves, sims } }); return replies.at(-1); };

test("a failed weights download is reported for the request that met it", async () => {
  const reply = await ask(1, "");
  assert.equal(reply.id, 1);
  assert.match(reply.error, /HTTP 500/);
});

test("the next request downloads the weights again and gets an answer", async () => {
  const reply = await ask(2, "4");
  assert.equal(reply.id, 2);
  assert.equal(reply.error, undefined);
  assert.equal(reply.priors.length, 7);
  assert.equal(fetches, 2);
});

test("a bad move string is an error reply, and the worker keeps answering", async () => {
  assert.ok((await ask(3, "9")).error);
  assert.equal((await ask(4, "44")).error, undefined);
});
