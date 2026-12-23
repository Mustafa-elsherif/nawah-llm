"""int8 weights: each row keeps one scale, computed from its largest value."""

from __future__ import annotations

import torch
from torch import Tensor


def quantize(weight: Tensor) -> tuple[Tensor, Tensor]:
    scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127
    return (weight / scale).round().clamp(-127, 127).to(torch.int8), scale


def dequantize(values: Tensor, scale: Tensor) -> Tensor:
    return values.float() * scale


def pack(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """Quantize matrices and leave the small normalisation gains alone."""
    packed: dict[str, Tensor] = {}
    for name, tensor in state.items():
        if tensor.ndim == 2:
            packed[f"{name}.int8"], packed[f"{name}.scale"] = quantize(tensor)
        else:
            packed[name] = tensor
    return packed


def unpack(packed: dict[str, Tensor]) -> dict[str, Tensor]:
    state: dict[str, Tensor] = {}
    for name, tensor in packed.items():
        if name.endswith(".int8"):
            base = name.removesuffix(".int8")
            state[base] = dequantize(tensor, packed[f"{base}.scale"])
        elif not name.endswith(".scale"):
            state[name] = tensor
    return state
