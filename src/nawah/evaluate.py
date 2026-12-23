"""Scores that can be compared between models with different tokenizers."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .model import Nawah


@torch.inference_mode()
def total_nats(model: Nawah, ids: np.ndarray, size: int = 16) -> float:
    """Summed loss over every token after the first, in windows with half overlap.

    Each token is scored once, and after the opening window it always has at
    least half a context of history.
    """
    model.eval()
    context, half = model.config.context, model.config.context // 2
    data = torch.from_numpy(ids.astype(np.int64))
    total, last = 0.0, len(data) - 1
    windows = [(0, min(context, last), 0)]
    while windows[-1][1] < last:
        end = min(windows[-1][1] + half, last)
        windows.append((end - context, end, windows[-1][1]))
    for i in range(0, len(windows), size):
        group = windows[i : i + size]
        if len({b - a for a, b, _ in group}) != 1:
            raise AssertionError("windows must share one length")
        x = torch.stack([data[a:b] for a, b, _ in group])
        y = torch.stack([data[a + 1 : b + 1] for a, b, _ in group])
        logits, _ = model(x)
        losses = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view(y.shape)
        for row, (a, _, scored) in zip(losses, group, strict=True):
            total += float(row[scored - a :].double().sum())
    return total


def report(nats: float, tokens: int, size_in_bytes: int) -> dict[str, float]:
    return {
        "perplexity": round(math.exp(nats / tokens), 2),
        "bits_per_byte": round(nats / math.log(2) / size_in_bytes, 4),
    }
