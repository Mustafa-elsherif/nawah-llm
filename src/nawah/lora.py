"""Low-rank adapters: teach a frozen model a task by training few weights."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .model import Nawah


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("the rank must be positive")
        self.base = base
        self.scale = alpha / rank
        self.down = nn.Parameter(torch.randn(rank, base.in_features) / rank**0.5)
        # Starting at zero means the adapted model begins identical to the base.
        self.up = nn.Parameter(torch.zeros(base.out_features, rank))

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) + F.linear(F.linear(x, self.down), self.up) * self.scale

    def merged(self) -> nn.Linear:
        with torch.no_grad():
            self.base.weight += self.up @ self.down * self.scale
        return self.base


def add_lora(model: Nawah, rank: int = 16, alpha: float = 32.0) -> list[nn.Parameter]:
    """Wrap every linear layer, freeze the rest, and return what should be trained."""
    model.requires_grad_(False)
    parameters: list[nn.Parameter] = []
    for block in model.blocks:
        for module in (block.attention, block.feed):
            for name, child in list(module.named_children()):
                if isinstance(child, nn.Linear):
                    layer = LoRALinear(child, rank, alpha)
                    setattr(module, name, layer)
                    parameters += [layer.down, layer.up]
    return parameters


def merge_lora(model: Nawah) -> Nawah:
    """Fold the adapters into the weights, so inference costs nothing extra."""
    for block in model.blocks:
        for module in (block.attention, block.feed):
            for name, child in list(module.named_children()):
                if isinstance(child, LoRALinear):
                    setattr(module, name, child.merged())
    return model.requires_grad_(True)
