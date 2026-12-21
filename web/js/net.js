// The policy-value net of src/c4zero/net.py, run on the batch-norm-folded weights from scripts/export_weights.py.
import { WIDTH, HEIGHT } from "./game.js";

const CELLS = WIDTH * HEIGHT;

// 'same' convolution with a k x k kernel over channels of a HEIGHT x WIDTH board; w is [out][in][k][k]
function conv(x, layer) {
  const [out, inn, k] = layer.shape;
  const pad = (k - 1) / 2;
  const y = new Float64Array(out * CELLS);
  for (let o = 0; o < out; o++) {
    for (let r = 0; r < HEIGHT; r++) {
      for (let c = 0; c < WIDTH; c++) {
        let sum = layer.b[o];
        for (let i = 0; i < inn; i++) {
          for (let ky = 0; ky < k; ky++) {
            const rr = r + ky - pad;
            if (rr < 0 || rr >= HEIGHT) continue;
            for (let kx = 0; kx < k; kx++) {
              const cc = c + kx - pad;
              if (cc < 0 || cc >= WIDTH) continue;
              sum += layer.w[((o * inn + i) * k + ky) * k + kx] * x[i * CELLS + rr * WIDTH + cc];
            }
          }
        }
        y[o * CELLS + r * WIDTH + c] = sum;
      }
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
