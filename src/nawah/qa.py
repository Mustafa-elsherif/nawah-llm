"""Question answering as text completion, for fine-tuning and scoring."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from .data import split_of
from .tokenizer import END, Tokenizer

IGNORE = -100


@dataclass(frozen=True, slots=True)
class Example:
    passage: str
    question: str
    answers: tuple[str, ...]


def read_examples(paths: Iterable[str | Path], split: str) -> list[Example]:
    """Questions whose article belongs to ``split``, the same split pretraining used."""
    found: list[Example] = []
    for path in paths:
        for article in json.loads(Path(path).read_text(encoding="utf-8"))["data"]:
            if split_of(article["title"]) != split:
                continue
            for paragraph in article["paragraphs"]:
                text = " ".join(paragraph["context"].split())
                for qa in paragraph["qas"]:
                    answers = tuple(
                        " ".join(a["text"].split()) for a in qa["answers"] if a["text"].strip()
                    )
                    if answers and text:
                        found.append(Example(text, " ".join(qa["question"].split()), answers))
    return found


def prompt_for(passage: str, question: str) -> str:
    return f"{passage}\nسؤال: {question}\nجواب:"


def encode_example(
    tokenizer: Tokenizer, example: Example, context: int
) -> tuple[list[int], list[int]] | None:
    """Inputs and targets, scoring the answer only. ``None`` when it does not fit."""
    prompt = [END, *tokenizer.encode(prompt_for(example.passage, example.question))]
    answer = [*tokenizer.encode(" " + example.answers[0]), END]
    ids = prompt + answer
    if len(ids) > context + 1:
        return None
    targets = [IGNORE] * (len(prompt) - 1) + answer
    return ids[:-1], targets


def pad(rows: Sequence[tuple[list[int], list[int]]]) -> tuple[Tensor, Tensor]:
    """Right padding: causal attention means real tokens never see it."""
    longest = max(len(x) for x, _ in rows)
    x = torch.full((len(rows), longest), END)
    y = torch.full((len(rows), longest), IGNORE)
    for i, (inputs, targets) in enumerate(rows):
        x[i, : len(inputs)] = torch.tensor(inputs)
        y[i, : len(targets)] = torch.tensor(targets)
    return x, y


def _words(text: str) -> list[str]:
    plain = "".join(c for c in text.lower() if unicodedata.category(c) != "Mn")
    return re.findall(r"\w+", plain)


def token_f1(prediction: str, answers: Sequence[str]) -> float:
    best = 0.0
    for answer in answers:
        a, b = _words(prediction), _words(answer)
        shared = sum((Counter(a) & Counter(b)).values())
        best = max(best, 2 * shared / (len(a) + len(b)) if a and b else 0.0)
    return best


def exact(prediction: str, answers: Sequence[str]) -> bool:
    return any(_words(prediction) == _words(a) for a in answers if _words(a))
