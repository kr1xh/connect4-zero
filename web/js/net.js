// The policy-value net of src/c4zero/net.py, run on the batch-norm-folded weights from scripts/export_weights.py.
import { WIDTH, HEIGHT } from "./game.js";

const CELLS = WIDTH * HEIGHT;

// 'same' convolution over channels of a HEIGHT x WIDTH board; w is [out][in][k][k] with k 1 or 3. The input is
// copied into a zero border first so the inner loops need no bounds checks.
const PAD_W = WIDTH + 2;
const PAD_H = HEIGHT + 2;

function padded(x, channels) {
  const xp = new Float64Array(channels * PAD_H * PAD_W + PAD_W); // the tail keeps the widest reads in range
  for (let i = 0; i < channels; i++) {
    for (let r = 0; r < HEIGHT; r++) {
      for (let c = 0; c < WIDTH; c++) xp[i * PAD_H * PAD_W + (r + 1) * PAD_W + c + 1] = x[i * CELLS + r * WIDTH + c];
    }
  }
  return xp;
}

function conv(x, layer) {
  const [out, inn, k] = layer.shape;
  const y = new Float64Array(out * CELLS);
  if (k === 1) {
    for (let o = 0; o < out; o++) {
      y.fill(layer.b[o], o * CELLS, (o + 1) * CELLS);
      for (let i = 0; i < inn; i++) {
        const w = layer.w[o * inn + i];
        for (let p = 0; p < CELLS; p++) y[o * CELLS + p] += w * x[i * CELLS + p];
      }
    }
    return y;
  }
  // Every output row is computed 9 cells wide so each inner loop is one flat run; the two extra cells
  // per row only read the zero border and are dropped at the end.
  const xp = padded(x, inn);
  const run = HEIGHT * PAD_W;
  const wide = new Float64Array(out * run);
  for (let o = 0; o < out; o++) {
    wide.fill(layer.b[o], o * run, (o + 1) * run);
    for (let i = 0; i < inn; i++) {
      for (let ky = 0; ky < 3; ky++) {
        for (let kx = 0; kx < 3; kx++) {
          const w = layer.w[((o * inn + i) * 3 + ky) * 3 + kx];
          const from = i * PAD_H * PAD_W + ky * PAD_W + kx;
          const to = o * run;
          for (let p = 0; p < run; p++) wide[to + p] += w * xp[from + p];
        }
      }
    }
    for (let r = 0; r < HEIGHT; r++) {
      for (let c = 0; c < WIDTH; c++) y[o * CELLS + r * WIDTH + c] = wide[o * run + r * PAD_W + c];
    }
  }
  return y;
}

function linear(x, layer) {
  const [out, inn] = layer.shape;
  const y = new Float64Array(out);
  for (let o = 0; o < out; o++) {
    let sum = layer.b[o];
    for (let i = 0; i < inn; i++) sum += layer.w[o * inn + i] * x[i];
    y[o] = sum;
  }
  return y;
}

const relu = (x) => x.map((v) => Math.max(v, 0));

export class Net {
  constructor(weights) {
    if (weights.version !== 1) throw new Error(`unknown weights version ${weights.version}`);
    this.weights = weights;
  }

  // Raw logits for the seven columns and the tanh value for the side to move; planes is Position.toPlanes().
  forward(planes) {
    const { stem, blocks, policy, value } = this.weights;
    let x = relu(conv(planes, stem));
    for (const block of blocks) {
      const inner = relu(conv(x, block.conv1));
      const outer = conv(inner, block.conv2);
      x = relu(x.map((v, i) => v + outer[i]));
    }
    const logits = linear(relu(conv(x, policy.conv)), policy.fc);
    const hidden = relu(linear(relu(conv(x, value.conv)), value.fc1));
    return { logits, value: Math.tanh(linear(hidden, value.fc2)[0]) };
  }

  // What the search wants: softmax priors over all seven columns, as NetEvaluator does, and the value.
  evaluate(position) {
    const { logits, value } = this.forward(position.toPlanes());
    const top = Math.max(...logits);
    const exps = Array.from(logits, (v) => Math.exp(v - top));
    const total = exps.reduce((a, b) => a + b, 0);
    return { priors: exps.map((v) => v / total), value };
  }
}
