"""Score question answering before and after fine-tuning; write docs/qa_results.json."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from nawah.checkpoint import load
from nawah.qa import encode_example, exact, prompt_for, read_examples, token_f1
from nawah.speculative import greedy

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"


def interval(values: list[float], groups: list[str], rounds: int = 2000) -> list[float]:
    """95% bootstrap interval over passages, since questions share them."""
    buckets: defaultdict[str, list[float]] = defaultdict(list)
    for value, group in zip(values, groups, strict=True):
        buckets[group].append(value)
    sums = np.array([sum(v) for v in buckets.values()])
    counts = np.array([len(v) for v in buckets.values()])
    picks = np.random.default_rng(7).integers(0, len(sums), (rounds, len(sums)))
    means = sums[picks].sum(1) / counts[picks].sum(1)
    return [round(float(v), 4) for v in np.percentile(means, [2.5, 97.5])]


def main() -> None:
    result: dict = {}
    for name, folder in (("before", "runs/base"), ("after", "runs/qa")):
        model, tokenizer = load(ROOT / folder)
        context = model.config.context
        examples = read_examples([RAW / "Arabic-SQuAD.json", RAW / "arcd-test.json"], "test")
        usable = [e for e in examples if encode_example(tokenizer, e, context)]
        f1, hits, calls, tokens, kept = [], [], 0, 0, 0
        for e in usable:
            prompt = prompt_for(e.passage, e.question)
            ids, used = greedy(model, tokenizer, prompt, max_tokens=30)
            text = tokenizer.decode(ids).strip()
            f1.append(token_f1(text, e.answers))
            hits.append(float(exact(text, e.answers)))
            kept += bool(text) and text in e.passage
            calls += used
            tokens += len(ids)
        result[name] = {
            "f1": round(float(np.mean(f1)), 4),
            "f1_ci95": interval(f1, [e.passage for e in usable]),
            "exact": round(float(np.mean(hits)), 4),
            "answer_is_in_passage": round(kept / len(usable), 4),
            "tokens_per_model_call": round(tokens / calls, 2),
        }
        result["questions"] = len(usable)
        result["questions_too_long"] = len(examples) - len(usable)
    (ROOT / "docs" / "qa_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
