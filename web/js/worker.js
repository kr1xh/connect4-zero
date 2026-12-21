// Runs the net off the page's thread: the search can take a second or two at the strongest setting.
import { Net } from "./net.js";
import { Position } from "./game.js";
import { think } from "./engine.js";

let net = null;

function loadNet() {
  const loading = fetch(new URL("../weights/main.json", import.meta.url))
    .then((r) => {
      if (!r.ok) throw new Error(`could not load the net (HTTP ${r.status})`);
      return r.json();
    })
    .then((weights) => new Net(weights));
  net = loading;
  // the request waiting on a failed load reports it, and the next request tries the download again
  loading.catch(() => { if (net === loading) net = null; });
  return loading;
}

loadNet(); // start the download before the first request

// A request is { id, moves: "4453", sims }; the answer is think()'s result, or { id, error }.
self.onmessage = async ({ data: { id, moves, sims } }) => {
  try {
    self.postMessage({ id, ...think(await (net ?? loadNet()), Position.fromMoves(moves), sims) });
  } catch (error) {
    self.postMessage({ id, error: error.message });
  }
};
