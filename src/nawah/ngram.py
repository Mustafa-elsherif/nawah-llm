"""Interpolated Kneser-Ney n-grams: the baseline a neural model must beat."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence


class KneserNey:
    def __init__(self, order: int, vocab_size: int, discount: float = 0.75) -> None:
        if order < 2:
            raise ValueError("the order must be at least 2")
        self.order, self.vocab_size, self.discount = order, vocab_size, discount

    def fit(self, ids: Sequence[int]) -> KneserNey:
        ids = tuple(int(i) for i in ids)
        counts = Counter(zip(*(ids[i:] for i in range(self.order)), strict=False))
        self.tables: list[tuple[dict, dict, dict]] = []
        for _ in range(self.order):
            totals: defaultdict[tuple, int] = defaultdict(int)
            kinds: defaultdict[tuple, int] = defaultdict(int)
            lower: Counter[tuple] = Counter()
            for gram, n in counts.items():
                totals[gram[:-1]] += n
                kinds[gram[:-1]] += 1
                lower[gram[1:]] += 1  # Distinct left contexts, not raw frequency.
            self.tables.append((counts, dict(totals), dict(kinds)))
            counts = lower
        self.tables.reverse()  # Shortest context first.
        return self

    def probability(self, context: tuple[int, ...], token: int) -> float:
        p = 1.0 / self.vocab_size
        for length, (counts, totals, kinds) in enumerate(self.tables):
            if length > len(context):
                break
            history = context[len(context) - length :]
            total = totals.get(history)
            if total is None:
                break
            kept = max(counts.get((*history, token), 0) - self.discount, 0.0)
            p = (kept + self.discount * kinds[history] * p) / total
        return p

    def total_nats(self, ids: Sequence[int]) -> float:
        ids = tuple(int(i) for i in ids)
        size = self.order - 1
        return -sum(
            math.log(self.probability(ids[max(i - size, 0) : i], ids[i]))
            for i in range(1, len(ids))
        )
