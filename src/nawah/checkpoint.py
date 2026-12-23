"""Save and load models as safetensors, which cannot run code when opened."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from safetensors.torch import load_file, save_file

from .model import Config, Nawah
from .quantize import pack, unpack
from .tokenizer import Tokenizer


def save(folder: str | Path, model: Nawah, tokenizer: Tokenizer, int8: bool = False) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()
    save_file(pack(state) if int8 else state, folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps(asdict(model.config), indent=2) + "\n")
    tokenizer.save(folder / "tokenizer.json")


def load(folder: str | Path) -> tuple[Nawah, Tokenizer]:
    folder = Path(folder)
    config = Config(**json.loads((folder / "config.json").read_text()))
    tokenizer = Tokenizer.load(folder / "tokenizer.json")
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("the tokenizer does not belong to this model")
    model = Nawah(config)
    model.load_state_dict(unpack(load_file(folder / "model.safetensors")))
    return model.eval(), tokenizer
