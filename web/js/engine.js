// What the page asks the net: its first guess for a position and, with simulations, its searched move.
import { runMcts, selectMove } from "./mcts.js";

// priors: the net's softmax over the legal columns, zero elsewhere. value: the net's score in (-1, 1) for
// the side to move. visits and move come from the search, and are null when sims is 0.
export function think(net, position, sims) {
  if (position.isTerminal()) throw new Error("the game is finished");
  const root = net.evaluate(position);
  const legal = root.priors.map((p, c) => (position.canPlay(c) ? p : 0));
  const total = legal.reduce((a, b) => a + b, 0);
  const priors = legal.map((p) => p / total);
  if (sims <= 0) return { priors, visits: null, value: root.value, move: null };
  const visits = runMcts(position, (p) => net.evaluate(p), sims);
  return { priors, visits, value: root.value, move: selectMove(visits) };
}
