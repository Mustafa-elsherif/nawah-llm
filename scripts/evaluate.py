"""Score the base model against the baselines; write docs/results.json."""

from __future__ import annotations

import json
import lzma
import tempfile
import time
from pathlib import Path

import numpy as np

from nawah.checkpoint import load, save
from nawah.data import encode_documents, read_articles, split_articles
from nawah.evaluate import report, total_nats
from nawah.generate import stream
from nawah.memorization import CopyDetector
from nawah.ngram import KneserNey

ROOT = Path(__file__).resolve().parent.parent
FILES = ("Arabic-SQuAD.json", "arcd-train.json", "arcd-test.json")


def main() -> None:
    model, tokenizer = load(ROOT / "runs" / "base")
    splits = split_articles(read_articles(ROOT / "data" / "raw" / f for f in FILES))
    train = encode_documents(tokenizer, splits["train"])
    result: dict = {
        "parameters": model.size(),
        "vocabulary": tokenizer.vocab_size,
        "tokens": {},
        "models": {},
    }
    test = encode_documents(tokenizer, splits["test"])
    size = sum(len(t.encode()) for t in splits["test"])
    for name, texts in splits.items():
        result["tokens"][name] = len(encode_documents(tokenizer, texts))
    scored = len(test) - 1

    for order in (2, 3, 4):
        nats = KneserNey(order, tokenizer.vocab_size).fit(train).total_nats(test)
        result["models"][f"Kneser-Ney {order}-gram"] = report(nats, scored, size)
    raw = "\n".join(splits["test"]).encode()
    result["xz_bits_per_byte"] = round(8 * len(lzma.compress(raw, preset=9)) / len(raw), 4)
    result["models"]["Nawah"] = report(total_nats(model, test), scored, size)

    with tempfile.TemporaryDirectory() as folder:
        save(folder, model, tokenizer, int8=True)
        small, _ = load(folder)
        result["models"]["Nawah int8"] = report(total_nats(small, test), scored, size)
        result["int8_megabytes"] = round(
            (Path(folder) / "model.safetensors").stat().st_size / 1e6, 2
        )
    result["float_megabytes"] = round(
        (ROOT / "runs" / "base" / "model.safetensors").stat().st_size / 1e6, 2
    )

    # Continue the first words of unseen passages, as a person would use it.
    detector = CopyDetector(train)
    shares, tokens, started = [], 0, time.perf_counter()
    for seed, text in enumerate(splits["test"][:100]):
        prompt = " ".join(text.split()[:5])
        ids = list(stream(model, tokenizer, prompt, max_tokens=100, seed=seed))
        shares.append(detector.copied_share(ids))
        tokens += len(ids)
    result["generation"] = {
        "samples": 100,
        "tokens_per_second": round(tokens / (time.perf_counter() - started)),
        "copied_share": round(float(np.mean(shares)), 4),
        "unseen_text_copied_share": round(detector.copied_share(test), 4),
    }
    (ROOT / "docs" / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
