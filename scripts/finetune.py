"""Teach the pretrained model to answer questions about a passage, using LoRA."""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import torch

from nawah.checkpoint import load, save
from nawah.lora import add_lora, merge_lora
from nawah.qa import encode_example, pad, read_examples

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--rate", type=float, default=2e-3)
    parser.add_argument("--rank", type=int, default=16)
    args = parser.parse_args()
    torch.manual_seed(7)
    rng = random.Random(7)  # noqa: S311 - shuffling, not security
    model, tokenizer = load(ROOT / "runs" / "base")
    context = model.config.context
    rows = [
        row
        for e in read_examples([RAW / "Arabic-SQuAD.json", RAW / "arcd-train.json"], "train")
        if (row := encode_example(tokenizer, e, context))
    ]
    parameters = add_lora(model, args.rank)
    trained = sum(p.numel() for p in parameters)
    print(f"{len(rows):,} examples, {trained:,} trained parameters", flush=True)
    optimizer = torch.optim.AdamW(parameters, lr=args.rate, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.rate, args.steps, pct_start=0.1)
    model.train()
    started, running = time.perf_counter(), 0.0
    for step in range(args.steps):
        x, y = pad(rng.sample(rows, args.batch))
        with torch.autocast("cpu", torch.bfloat16):
            loss = model.loss(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        schedule.step()
        running += loss.item()
        if (step + 1) % 100 == 0:
            minutes = (time.perf_counter() - started) / 60
            print(f"step {step + 1}: loss {running / 100:.3f}, {minutes:.1f} min", flush=True)
            running = 0.0
    save(ROOT / "runs" / "qa", merge_lora(model), tokenizer)


if __name__ == "__main__":
    main()
