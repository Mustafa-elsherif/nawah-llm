"""Train the tokenizer and the model. Stops at a step count and keeps the best checkpoint."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from nawah.checkpoint import save
from nawah.data import batch, encode_documents, read_chronicles, split_articles
from nawah.evaluate import total_nats
from nawah.model import Config, Nawah
from nawah.tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parent.parent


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
    parser.add_argument("--resume", action="store_true", help="go on from the last saved state")
    args = parser.parse_args()

    torch.manual_seed(7)
    generator = torch.Generator().manual_seed(7)
    splits = split_articles(read_chronicles(ROOT / "data" / "books"))
    tokenizer = Tokenizer.train(splits["train"], args.vocab)
    train = encode_documents(tokenizer, splits["train"])
    valid = encode_documents(tokenizer, splits["valid"])
    model = Nawah(Config(vocab_size=tokenizer.vocab_size))
    optimizer = optimizer_for(model, args.rate)
    print(f"{model.size():,} parameters, {len(train):,} training tokens", flush=True)

    history, best, started = [], float("inf"), time.perf_counter()
    running, first, state_file = 0.0, 0, args.out / "state.pt"
    if args.resume and state_file.exists():
        state = torch.load(state_file, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["generator"])
        torch.set_rng_state(state["dropout"])
        history, best, first = state["history"], state["best"], state["step"]
        started -= history[-1]["minutes"] * 60
        print(f"going on from step {first}", flush=True)
    for step in range(first, args.steps):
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
            # Enough to go on from here with the same batches after an interruption.
            partial = state_file.with_suffix(".part")
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "generator": generator.get_state(),
                    "dropout": torch.get_rng_state(),
                    "history": history,
                    "best": best,
                    "step": step + 1,
                },
                partial,
            )
            partial.replace(state_file)
    (ROOT / "docs" / "training.json").write_text(json.dumps(history, indent=1) + "\n")


if __name__ == "__main__":
    main()
