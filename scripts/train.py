"""Train the tokenizer and the model. Stops at a step count and keeps the best checkpoint."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from nawah.checkpoint import save
from nawah.data import batch, encode_documents, read_articles, split_articles
from nawah.evaluate import total_nats
from nawah.model import Config, Nawah
from nawah.tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
FILES = ("Arabic-SQuAD.json", "arcd-train.json", "arcd-test.json")


def learning_rate(step: int, steps: int, peak: float, warmup: int = 100) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(steps - warmup, 1)
    return peak * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress)))


def optimizer_for(model: Nawah, rate: float) -> torch.optim.Optimizer:
    """Weight decay applies to matrices only, not to normalisation gains."""
    parameters = list(model.parameters())
    groups = [
        {"params": [p for p in parameters if p.ndim >= 2], "weight_decay": 0.1},
        {"params": [p for p in parameters if p.ndim < 2], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=rate, betas=(0.9, 0.95), fused=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2600)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--rate", type=float, default=2e-3)
    parser.add_argument("--vocab", type=int, default=4096)
    parser.add_argument("--every", type=int, default=200)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "base")
    args = parser.parse_args()

    torch.manual_seed(7)
    generator = torch.Generator().manual_seed(7)
    splits = split_articles(read_articles(ROOT / "data" / "raw" / f for f in FILES))
    tokenizer = Tokenizer.train(splits["train"], args.vocab)
    train = encode_documents(tokenizer, splits["train"])
    valid = encode_documents(tokenizer, splits["valid"])
    model = Nawah(Config(vocab_size=tokenizer.vocab_size))
    optimizer = optimizer_for(model, args.rate)
    print(f"{model.size():,} parameters, {len(train):,} training tokens", flush=True)

    history, best, started = [], float("inf"), time.perf_counter()
    running = 0.0
    for step in range(args.steps):
        model.train()
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, args.steps, args.rate)
        x, y = batch(train, args.batch, model.config.context, generator)
        with torch.autocast("cpu", torch.bfloat16):
            loss = model.loss(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if not math.isfinite(loss.item()):
            raise SystemExit(f"the loss stopped being finite at step {step}")
        running += loss.item()
        if (step + 1) % args.every == 0 or step + 1 == args.steps:
            count = (step % args.every) + 1
            score = total_nats(model, valid) / (len(valid) - 1)
            history.append(
                {
                    "step": step + 1,
                    "train": round(running / count, 4),
                    "valid": round(score, 4),
                    "minutes": round((time.perf_counter() - started) / 60, 1),
                }
            )
            print(history[-1], flush=True)
            running = 0.0
            if score < best:
                best = score
                save(args.out, model, tokenizer)
    (ROOT / "docs" / "training.json").write_text(json.dumps(history, indent=1) + "\n")


if __name__ == "__main__":
    main()
