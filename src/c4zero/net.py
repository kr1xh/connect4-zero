"""The policy-value network: a small ResNet over the 2 x 6 x 7 board planes.

Input is `Position.to_planes()`: stones of the side to move, then of the opponent. The policy
head gives one logit per column and the value head a tanh score for the side to move, the
convention `mcts.Evaluator` uses.

With `symmetric=True` the outputs are averaged over the board and its mirror image, so a
mirrored position gets exactly mirrored logits and the same value. A plain convolution cannot
promise that, and tying the kernels to be mirror-symmetric would stop it telling the two
diagonals apart. The price is twice the evaluation work, so it is off by default and self-play
trains on mirrored copies of its positions instead.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from c4zero.game import HEIGHT, WIDTH, Position

# Chosen with scripts/time_net.py: a batch of 256 evaluates in about 11 ms on the 4-core laptop. Two
# blocks give five 3x3 convolutions, enough for every cell to see the whole 7-column board.
FILTERS, BLOCKS = 24, 2


class _ResidualBlock(nn.Module):
    def __init__(self, filters: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(filters, filters, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(filters)
        self.conv2 = nn.Conv2d(filters, filters, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(filters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.relu(self.bn1(self.conv1(x)))
        return torch.relu(x + self.bn2(self.conv2(out)))


class PolicyValueNet(nn.Module):
    def __init__(self, filters: int = FILTERS, blocks: int = BLOCKS, symmetric: bool = False) -> None:
        super().__init__()
        self.symmetric = symmetric
        self.config = {"filters": filters, "blocks": blocks, "symmetric": symmetric}  # to rebuild it elsewhere
        self.stem = nn.Sequential(nn.Conv2d(2, filters, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(filters), nn.ReLU())
        self.tower = nn.Sequential(*[_ResidualBlock(filters) for _ in range(blocks)])
        cells = HEIGHT * WIDTH
        self.policy_head = nn.Sequential(nn.Conv2d(filters, 2, 1, bias=False), nn.BatchNorm2d(2), nn.ReLU(),
                                         nn.Flatten(), nn.Linear(2 * cells, WIDTH))
        self.value_head = nn.Sequential(nn.Conv2d(filters, 1, 1, bias=False), nn.BatchNorm2d(1), nn.ReLU(),
                                        nn.Flatten(), nn.Linear(cells, 64), nn.ReLU(), nn.Linear(64, 1))

    def _heads(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        trunk = self.tower(self.stem(x))
        return self.policy_head(trunk), self.value_head(trunk).squeeze(-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(logits (B, 7), value (B,) in (-1, 1)) for planes x of shape (B, 2, 6, 7)."""
        if tuple(x.shape[1:]) != (2, HEIGHT, WIDTH):
            raise ValueError(f"expected input of shape (batch, 2, {HEIGHT}, {WIDTH}), got {tuple(x.shape)}")
        if not self.symmetric:
            logits, value = self._heads(x)
            return logits, torch.tanh(value)
        both_logits, both_value = self._heads(torch.cat([x, x.flip(-1)]))
        logits, mirrored_logits = both_logits.chunk(2)
        value, mirrored_value = both_value.chunk(2)
        return (logits + mirrored_logits.flip(-1)) / 2, torch.tanh((value + mirrored_value) / 2)


class NetEvaluator:
    """An `mcts.Evaluator` backed by a network: softmax priors and the value for the side to move."""

    def __init__(self, model: PolicyValueNet) -> None:
        self.model = model

    def __call__(self, positions: list[Position]) -> tuple[np.ndarray, np.ndarray]:
        x = torch.from_numpy(np.stack([p.to_planes() for p in positions]))
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                logits, value = self.model(x)
        finally:
            self.model.train(was_training)
        priors, values = torch.softmax(logits, dim=-1).numpy(), value.numpy()
        if not (np.isfinite(priors).all() and np.isfinite(values).all()):
            raise FloatingPointError("the network gave a non-finite prior or value; its weights are broken")
        return priors, values
