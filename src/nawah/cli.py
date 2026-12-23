"""Command line: ``nawah write`` continues a text, ``nawah info`` describes a model."""

from __future__ import annotations

import argparse
from pathlib import Path

from .checkpoint import load
from .generate import complete


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nawah", description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("model"))
    commands = parser.add_subparsers(dest="command", required=True)
    write = commands.add_parser("write", help="continue an Arabic text")
    write.add_argument("prompt")
    write.add_argument("--max-tokens", type=int, default=80)
    write.add_argument("--temperature", type=float, default=0.8)
    write.add_argument("--top-k", type=int, default=50)
    write.add_argument("--top-p", type=float, default=0.95)
    write.add_argument("--seed", type=int)
    commands.add_parser("info", help="show the size and shape of a model")
    args = parser.parse_args(argv)

    model, tokenizer = load(args.model)
    if args.command == "info":
        print(f"{model.size():,} parameters")
        for name, value in vars(model.config).items():
            print(f"{name}: {value}")
        return 0
    print(
        complete(
            model, tokenizer, args.prompt, max_tokens=args.max_tokens,
            temperature=args.temperature, top_k=args.top_k, top_p=args.top_p, seed=args.seed,
        )
    )  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
