// PUCT search for one root, a port of run_mcts in src/c4zero/mcts.py without root noise.
// The arithmetic is written in the same order as the Python so that visit counts match exactly.
import { WIDTH } from "./game.js";

export const CENTER_ORDER = [3, 2, 4, 1, 5, 0, 6];

class Node {
  constructor(pos) {
    this.pos = pos;
    this.legal = Array.from({ length: WIDTH }, (_, c) => pos.canPlay(c));
    this.P = null;
    this.N = new Array(WIDTH).fill(0);
    this.W = new Array(WIDTH).fill(0);
    this.children = new Array(WIDTH).fill(null);
  }

  expand(priors) {
    const p = priors.map((v, c) => (this.legal[c] ? v : 0));
    const total = p.reduce((a, b) => a + b, 0);
    const count = this.legal.filter(Boolean).length;
    this.P = total > 0 ? p.map((v) => v / total) : this.legal.map((l) => (l ? 1 : 0) / count);
  }

  select(cPuct) {
    const sqrtN = Math.sqrt(Math.max(this.N.reduce((a, b) => a + b, 0), 1));
    let best = -1;
    let bestScore = -Infinity;
    for (let c = 0; c < WIDTH; c++) {
      if (!this.legal[c]) continue;
      const q = this.N[c] > 0 ? this.W[c] / this.N[c] : 0;
      const score = q + (cPuct * this.P[c] * sqrtN) / (1 + this.N[c]);
      if (best === -1 || score > bestScore) [best, bestScore] = [c, score];
    }
    return best;
  }
}

// value is for the side to move at the leaf, which is the opponent of the last mover on the path
function backup(path, value) {
  for (let i = path.length - 1; i >= 0; i--) {
    const [node, col] = path[i];
    value = -value;
    node.N[col] += 1;
    node.W[col] += value;
  }
}

// Visit counts per column. evaluate(position) returns { priors, value } for the side to move.
export function runMcts(root, evaluate, nSims, cPuct = 1.5) {
  if (root.isTerminal()) throw new Error("runMcts needs a root that is not finished");
  const tree = new Node(root);
  tree.expand(evaluate(root).priors);
  for (let s = 0; s < nSims; s++) {
    let node = tree;
    const path = [];
    for (;;) {
      const col = node.select(cPuct);
      path.push([node, col]);
      const child = node.children[col] ?? (node.children[col] = new Node(node.pos.play(col)));
      if (child.pos.isTerminal()) {
        backup(path, child.pos.lastPlayerWon() ? -1 : 0);
        break;
      }
      if (child.P === null) {
        const { priors, value } = evaluate(child.pos);
        child.expand(priors);
        backup(path, value);
        break;
      }
      node = child;
    }
  }
  return tree.N.slice();
}

// Most visited column, ties to the more central one (temperature 0 in select_move).
export function selectMove(visits) {
  const top = Math.max(...visits);
  return CENTER_ORDER.find((c) => visits[c] === top);
}
