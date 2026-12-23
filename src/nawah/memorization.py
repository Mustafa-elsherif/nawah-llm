"""How much generated text is copied from the training data."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class CopyDetector:
    def __init__(self, train: Sequence[int], span: int = 12) -> None:
        self.span = span
        data = np.asarray(train, dtype=np.uint16)
        self._seen = {data[i : i + span].tobytes() for i in range(max(len(data) - span + 1, 0))}

    def copied_share(self, ids: Sequence[int]) -> float:
        """Share of tokens inside a run of ``span`` tokens that training contains."""
        data = np.asarray(ids, dtype=np.uint16)
        if not len(data):
            return 0.0
        copied = np.zeros(len(data), dtype=bool)
        for i in range(len(data) - self.span + 1):
            if data[i : i + self.span].tobytes() in self._seen:
                copied[i : i + self.span] = True
        return float(copied.mean())
