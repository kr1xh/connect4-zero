"""Times the policy-value network to choose its size: a batch of 256 should take about 10 ms.

    python scripts/time_net.py

Evaluation is the forward pass under no_grad, as search calls it; training is forward, backward and
an Adam step. Medians over repeated runs, on all the cores torch is given.
"""
import statistics
import time

import torch

from c4zero.net import PolicyValueNet

BATCH = 256
CANDIDATES = [(16, 2), (16, 4), (24, 2), (24, 3), (32, 1), (32, 2), (32, 3), (48, 2), (64, 3)]


def median_ms(fn, repeats: int = 25, warmup: int = 5) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def main() -> None:
    torch.manual_seed(0)
    x = torch.rand(BATCH, 2, 6, 7)
    print(f"torch {torch.__version__}, {torch.get_num_threads()} threads, batch {BATCH}")
    print(f"{'filters':>7} {'blocks':>6} {'params':>9} {'eval ms':>9} {'eval ms (plain)':>16} {'train ms':>9}")
    for filters, blocks in CANDIDATES:
        model = PolicyValueNet(filters, blocks, symmetric=True)
        plain = PolicyValueNet(filters, blocks, symmetric=False).eval()
        params = sum(p.numel() for p in model.parameters())
        model.eval()

        def evaluate(m=model):
            with torch.no_grad():
                m(x)

        def evaluate_plain(m=plain):
            with torch.no_grad():
                m(x)

        trainee = PolicyValueNet(filters, blocks, symmetric=True).train()
        optimizer = torch.optim.Adam(trainee.parameters())

        def train_step():
            optimizer.zero_grad()
            logits, value = trainee(x)
            (logits.logsumexp(-1).mean() + value.pow(2).mean()).backward()
            optimizer.step()

        print(f"{filters:>7} {blocks:>6} {params:>9,} {median_ms(evaluate):>9.1f} "
              f"{median_ms(evaluate_plain):>16.1f} {median_ms(train_step, repeats=10):>9.1f}")


if __name__ == "__main__":
    main()
