"""Sampling with a key-value cache."""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor

from .model import Nawah
from .tokenizer import END, Tokenizer


def filter_logits(logits: Tensor, top_k: int = 0, top_p: float = 1.0) -> Tensor:
    """Remove unlikely tokens. The most likely token always survives."""
    if top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p < 1.0:
        ordered, index = logits.sort(descending=True)
        probabilities = ordered.softmax(-1)
        before = probabilities.cumsum(-1) - probabilities
        remove = before >= top_p
        remove[0] = False
        logits = logits.masked_fill(remove.scatter(0, index, remove), float("-inf"))
    return logits


@torch.inference_mode()
def stream(
    model: Nawah,
    tokenizer: Tokenizer,
    prompt: str = "",
    max_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    seed: int | None = None,
) -> Iterator[int]:
    """Yield token ids until the document ends or ``max_tokens`` is reached."""
    if temperature < 0 or not 0 < top_p <= 1 or top_k < 0:
        raise ValueError("sampling settings are out of range")
    model.eval()
    generator = torch.Generator()
    generator.manual_seed(seed) if seed is not None else generator.seed()
    context = model.config.context
    ids = [END, *tokenizer.encode(prompt)]
    logits, cache = model(torch.tensor([ids[-context:]]))
    for _ in range(max_tokens):
        scores = logits[0, -1].float()
        if temperature == 0:
            token = int(scores.argmax())
        else:
            kept = filter_logits(scores / temperature, top_k, top_p)
            token = int(torch.multinomial(kept.softmax(-1), 1, generator=generator))
        if token == END:
            return
        yield token
        ids.append(token)
        if cache[0][0].shape[2] >= context:
            # The window is full: restart from its recent half.
            logits, cache = model(torch.tensor([ids[-context // 2 :]]))
        else:
            logits, cache = model(torch.tensor([[token]]), cache)


def complete(model: Nawah, tokenizer: Tokenizer, prompt: str = "", **settings) -> str:
    text = tokenizer.decode(stream(model, tokenizer, prompt, **settings))
    # A token limit can cut a letter in half; drop that partial letter.
    return prompt + text.rstrip("\ufffd")
