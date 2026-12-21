"""Export a trained net for the browser: web/weights/main.json and golden.json.

    python scripts/export_weights.py --models models/main --generation 463

Each batch-norm layer is folded into the convolution before it, so the page only needs convolutions,
ReLU and linear layers. golden.json holds torch's answers on a few positions, so CI can check that
the JavaScript, run on the shipped weights, gives the same numbers.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
from c4zero.game import Position  # noqa: E402
from c4zero.net import PolicyValueNet  # noqa: E402
from c4zero.train import load_checkpoint  # noqa: E402

DIGITS = 8  # significant digits: enough for float32 to stay far inside the 1e-4 parity limit


def _numbers(t: torch.Tensor) -> list[float]:
    return [float(f"{v:.{DIGITS}g}") for v in t.detach().double().flatten().tolist()]


def _conv(conv: torch.nn.Conv2d, bn: torch.nn.BatchNorm2d) -> dict:
    """The convolution with its batch-norm folded in: bn(conv(x)) == conv'(x)."""
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return {"shape": list(conv.weight.shape), "w": _numbers(conv.weight * scale[:, None, None, None]),
            "b": _numbers(bn.bias - bn.running_mean * scale)}


def _linear(layer: torch.nn.Linear) -> dict:
    return {"shape": list(layer.weight.shape), "w": _numbers(layer.weight), "b": _numbers(layer.bias)}


def export_model(model: PolicyValueNet, generation: int) -> dict:
    if model.symmetric:
        raise ValueError("the page runs the plain net; a symmetric one would need both mirror passes")
    model = model.eval()
    policy, value = model.policy_head, model.value_head
    return {
        "version": 1, "generation": generation, "filters": model.config["filters"],
        "stem": _conv(model.stem[0], model.stem[1]),
        "blocks": [{"conv1": _conv(b.conv1, b.bn1), "conv2": _conv(b.conv2, b.bn2)} for b in model.tower],
        "policy": {"conv": _conv(policy[0], policy[1]), "fc": _linear(policy[4])},
        "value": {"conv": _conv(value[0], value[1]), "fc1": _linear(value[4]), "fc2": _linear(value[6])},
    }


def golden(model: PolicyValueNet, n: int = 30, seed: int = 0) -> list[dict]:
    """Torch's raw logits and value on n random unfinished positions, 2 to 40 moves in."""
    rng, out = random.Random(seed), []
    while len(out) < n:
        pos, moves = Position(), ""
        for _ in range(rng.randint(2, 40)):
            if pos.is_terminal():
                break
            col = rng.choice(pos.legal_moves())
            pos, moves = pos.play(col), moves + str(col + 1)
        if pos.is_terminal():
            continue
        with torch.no_grad():
            logits, value = model.eval()(torch.from_numpy(pos.to_planes()[None]))
        out.append({"moves": moves, "logits": _numbers(logits[0]), "value": float(f"{float(value[0]):.{DIGITS}g}")})
    return out


def write(data, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8", newline="\n")


def load_net(models: Path, generation: int) -> PolicyValueNet:
    config = load_checkpoint(models / "checkpoint.pt")["config"]  # the weights alone do not say their shape
    model = PolicyValueNet(config["filters"], config["blocks"])
    model.load_state_dict(torch.load(models / f"gen_{generation:03d}.pt", weights_only=True))
    return model.eval()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", type=Path, default=REPO / "models" / "main")
    ap.add_argument("--generation", type=int, required=True)
    ap.add_argument("--out", type=Path, default=REPO / "web" / "weights")
    args = ap.parse_args()
    model = load_net(args.models, args.generation)
    write(export_model(model, args.generation), args.out / "main.json")
    write(golden(model), args.out / "golden.json")
    for name in ("main.json", "golden.json"):
        print(f"{args.out / name}: {(args.out / name).stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
