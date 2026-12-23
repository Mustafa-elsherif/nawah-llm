"""Documents, article-level splits and token files."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch

from .tokenizer import END, Tokenizer


def read_articles(paths: Iterable[str | Path]) -> dict[str, list[str]]:
    """Unique passages grouped by article title."""
    seen: set[str] = set()
    articles: dict[str, list[str]] = {}
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        for article in payload["data"]:
            for paragraph in article["paragraphs"]:
                text = " ".join(paragraph["context"].split())
                if text and text not in seen:
                    seen.add(text)
                    articles.setdefault(article["title"], []).append(text)
    return articles


def split_of(title: str) -> str:
    """A fixed split per article: 90% train, 5% validation, 5% test.

    Hashing the title keeps an article in one split forever, so passages of a
    training article can never appear in the test score.
    """
    bucket = int(hashlib.sha256(title.encode()).hexdigest(), 16) % 20
    return {0: "test", 1: "valid"}.get(bucket, "train")


def split_articles(articles: dict[str, list[str]]) -> dict[str, list[str]]:
    splits: dict[str, list[str]] = {"train": [], "valid": [], "test": []}
    for title in sorted(articles):
        splits[split_of(title)].extend(articles[title])
    return splits


def encode_documents(tokenizer: Tokenizer, texts: Iterable[str]) -> np.ndarray:
    ids: list[int] = []
    for text in texts:
        ids.append(END)
        ids.extend(tokenizer.encode(text))
    ids.append(END)
    return np.asarray(ids, dtype=np.uint16)


def batch(
    ids: np.ndarray, size: int, context: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random windows and the same windows shifted by one token."""
    starts = torch.randint(0, len(ids) - context, (size,), generator=generator)
    window = np.stack([ids[s : s + context + 1] for s in starts.tolist()]).astype(np.int64)
    block = torch.from_numpy(window)
    return block[:, :-1], block[:, 1:]
