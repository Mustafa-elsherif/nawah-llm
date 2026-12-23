"""Prompt-lookup decoding: guess the next tokens from earlier text.

When the last few tokens already appeared, the tokens that followed them are
proposed and checked in one pass. Greedy output is unchanged; only the number
of model calls drops.
"""

from __future__ import annotations

import torch

from .model import Cache, Nawah
from .tokenizer import END, Tokenizer


def propose(ids: list[int], match: int, length: int) -> list[int]:
    """Tokens that followed the most recent earlier copy of the last ``match`` tokens."""
    tail = ids[-match:]
    for start in range(len(ids) - match - 1, -1, -1):
        if ids[start : start + match] == tail:
            return ids[start + match : start + match + length]
    return []


def _trim(cache: Cache, length: int) -> Cache:
    return [(k[:, :, :length], v[:, :, :length]) for k, v in cache]


@torch.inference_mode()
def greedy(
    model: Nawah,
    tokenizer: Tokenizer,
    prompt: str,
    max_tokens: int = 40,
    match: int = 2,
    guess: int = 8,
) -> tuple[list[int], int]:
    """Greedy continuation and the number of model calls it took."""
    model.eval()
    ids = [END, *tokenizer.encode(prompt)]
    start, context = len(ids), model.config.context
    if start >= context:
        raise ValueError("the prompt fills the whole context")
    limit = min(start + max_tokens, context)
    logits, cache = model(torch.tensor([ids]))
    calls = 1
    token = int(logits[0, -1].argmax())
    while token != END:
        ids.append(token)
        if len(ids) >= limit:
            break
        draft = propose(ids, match, min(guess, limit - len(ids))) if guess else []
        logits, cache = model(torch.tensor([[token, *draft]]), cache)
        calls += 1
        choices = logits[0].argmax(-1).tolist()
        accepted = 0
        while accepted < len(draft) and draft[accepted] == choices[accepted] != END:
            accepted += 1
        ids.extend(draft[:accepted])
        cache = _trim(cache, len(ids))
        token = choices[accepted]
        if len(ids) >= limit:
            break
    return ids[start:], calls
