"""A decoder-only transformer: RMSNorm, rotary positions, SwiGLU, tied embeddings."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class Config:
    vocab_size: int = 4096
    context: int = 256
    width: int = 192
    layers: int = 6
    heads: int = 6
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.width % self.heads or (self.width // self.heads) % 2:
            raise ValueError("width must divide into heads of even size")
        if min(self.vocab_size, self.context, self.width, self.layers, self.heads) < 1:
            raise ValueError("every size must be positive")


Cache = list[tuple[Tensor, Tensor]]


def rotary_angles(size: int, length: int) -> Tensor:
    speeds = 10_000.0 ** (-torch.arange(0, size, 2).float() / size)
    return torch.outer(torch.arange(length).float(), speeds)


def rotate(x: Tensor, angles: Tensor) -> Tensor:
    """Rotate pairs of channels by an angle that grows with position."""
    a, b = x.chunk(2, dim=-1)
    cos, sin = angles.cos(), angles.sin()
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)


class Attention(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.heads, self.dropout = c.heads, c.dropout
        self.qkv = nn.Linear(c.width, 3 * c.width, bias=False)
        self.out = nn.Linear(c.width, c.width, bias=False)

    def forward(
        self, x: Tensor, angles: Tensor, past: tuple[Tensor, Tensor] | None
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        batch, length, width = x.shape
        shape = (batch, length, self.heads, width // self.heads)
        q, k, v = (t.view(shape).transpose(1, 2) for t in self.qkv(x).chunk(3, dim=-1))
        q, k = rotate(q, angles), rotate(k, angles)
        mask = None
        if past is not None:
            seen = past[0].shape[2]
            k, v = torch.cat((past[0], k), 2), torch.cat((past[1], v), 2)
            # New tokens see everything cached and only earlier new tokens.
            mask = torch.ones(length, seen + length, dtype=torch.bool, device=x.device).tril(seen)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=mask is None,
            dropout_p=self.dropout if self.training else 0.0,
        )  # fmt: skip
        return self.out(y.transpose(1, 2).reshape(batch, length, width)), (k, v)


class SwiGLU(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        hidden = 32 * round(c.width * 8 / 3 / 32) or 32
        self.gate = nn.Linear(c.width, 2 * hidden, bias=False)
        self.out = nn.Linear(hidden, c.width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate, value = self.gate(x).chunk(2, dim=-1)
        return self.out(F.silu(gate) * value)


class Block(nn.Module):
    def __init__(self, c: Config) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.RMSNorm(c.width), nn.RMSNorm(c.width)
        self.attention, self.feed = Attention(c), SwiGLU(c)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x: Tensor, angles: Tensor, past):
        y, present = self.attention(self.norm1(x), angles, past)
        x = x + self.drop(y)
        return x + self.drop(self.feed(self.norm2(x))), present


class Nawah(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = nn.RMSNorm(config.width)
        angles = rotary_angles(config.width // config.heads, config.context)
        self.register_buffer("angles", angles, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("out.weight"):  # Keep the residual stream stable with depth.
                nn.init.normal_(p, std=0.02 / (2 * config.layers) ** 0.5)

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, ids: Tensor, cache: Cache | None = None) -> tuple[Tensor, Cache]:
        seen = cache[0][0].shape[2] if cache else 0
        if seen + ids.shape[1] > self.config.context:
            raise ValueError("the input is longer than the context")
        x = self.embed(ids)
        angles = self.angles[seen : seen + ids.shape[1]]
        present: Cache = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, angles, cache[i] if cache else None)
            present.append(kv)
        return F.linear(self.norm(x), self.embed.weight), present

    def loss(self, ids: Tensor, targets: Tensor) -> Tensor:
        logits, _ = self(ids)
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten())

    def size(self) -> int:
        return sum(p.numel() for p in self.parameters())
