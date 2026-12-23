"""Byte-level BPE written from scratch.

Working on UTF-8 bytes means any text can be encoded and decoded exactly, with
no unknown token. Merges never cross word boundaries.
"""

from __future__ import annotations

import heapq
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

END = 256  # Separates documents. It can never be produced from text.
_FIRST_MERGE = 257
_WORD = re.compile(r" ?[^\W\d_]+| ?\d| ?[^\s\w]+|\s+(?!\S)|\s+|_+")

Pair = tuple[int, int]


def _merge(ids: tuple[int, ...], pair: Pair, new: int) -> tuple[int, ...]:
    out: list[int] = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class Tokenizer:
    def __init__(self, merges: list[Pair]) -> None:
        self.merges = [tuple(m) for m in merges]
        self.ranks = {pair: _FIRST_MERGE + i for i, pair in enumerate(self.merges)}
        self.pieces: list[bytes] = [bytes([i]) for i in range(256)] + [b""]
        for a, b in self.merges:
            limit = len(self.pieces)
            if not (0 <= a < limit and 0 <= b < limit) or END in (a, b):
                raise ValueError("a merge refers to a token that does not exist yet")
            self.pieces.append(self.pieces[a] + self.pieces[b])
        self._encode_word = lru_cache(maxsize=100_000)(self._encode_word)

    @property
    def vocab_size(self) -> int:
        return len(self.pieces)

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int) -> Tokenizer:
        if vocab_size < _FIRST_MERGE:
            raise ValueError(f"the vocabulary needs at least {_FIRST_MERGE} tokens")
        counts = Counter(w for text in texts for w in _WORD.findall(text))
        words = [tuple(w.encode()) for w in counts]
        freq = list(counts.values())
        pairs: Counter[Pair] = Counter()
        where: defaultdict[Pair, set[int]] = defaultdict(set)
        for i, ids in enumerate(words):
            for pair in zip(ids, ids[1:], strict=False):
                pairs[pair] += freq[i]
                where[pair].add(i)
        # Stale heap entries are skipped when their count no longer matches.
        heap = [(-n, p) for p, n in pairs.items()]
        heapq.heapify(heap)
        merges: list[Pair] = []
        while len(merges) < vocab_size - _FIRST_MERGE and heap:
            negative, pair = heapq.heappop(heap)
            if pairs[pair] != -negative:
                continue
            if -negative < 2:
                break
            new = _FIRST_MERGE + len(merges)
            merges.append(pair)
            changed: set[Pair] = set()
            for i in where.pop(pair):
                old, ids = words[i], _merge(words[i], pair, new)
                for p in zip(old, old[1:], strict=False):
                    pairs[p] -= freq[i]
                    changed.add(p)
                for p in zip(ids, ids[1:], strict=False):
                    pairs[p] += freq[i]
                    where[p].add(i)
                    changed.add(p)
                words[i] = ids
            for p in changed:
                if pairs[p] > 0:
                    heapq.heappush(heap, (-pairs[p], p))
        return cls(merges)

    def _encode_word(self, word: str) -> tuple[int, ...]:
        ids = tuple(word.encode())
        while len(ids) > 1:
            best = min(
                zip(ids, ids[1:], strict=False), key=lambda p: self.ranks.get(p, float("inf"))
            )
            if best not in self.ranks:
                break
            ids = _merge(ids, best, self.ranks[best])
        return ids

    def encode(self, text: str) -> list[int]:
        return [i for word in _WORD.findall(text) for i in self._encode_word(word)]

    def decode(self, ids: Iterable[int]) -> str:
        return b"".join(self.pieces[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"merges": self.merges}), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Tokenizer:
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["merges"])
