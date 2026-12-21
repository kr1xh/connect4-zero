// Runs the net off the page's thread: the search can take a second or two at the strongest setting.
import { Net } from "./net.js";
import { Position } from "./game.js";
import { think } from "./engine.js";

const net = fetch(new URL("../weights/main.json", import.meta.url))
  .then((r) => {
    if (!r.ok) throw new Error(`could not load the net (HTTP ${r.status})`);
    return r.json();
  })
  .then((weights) => new Net(weights));
net.catch(() => {}); // reported with the first request instead

// A request is { id, moves: "4453", sims }; the answer is think()'s result, or { id, error }.
self.onmessage = async ({ data: { id, moves, sims } }) => {
  try {
    self.postMessage({ id, ...think(await net, Position.fromMoves(moves), sims) });
  } catch (error) {
    self.postMessage({ id, error: error.message });
  }
};
