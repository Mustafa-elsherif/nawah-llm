"""Write tests/parity.json: what the shipped int8 model predicts after a few chronicle openings.

The browser engine must give the same token ids and the same five best next tokens.
"""

import json
from pathlib import Path

import torch

from nawah.checkpoint import load

ROOT = Path(__file__).resolve().parent.parent
TEXTS = [
    "ثم دخلت سنة",
    "وفي شهر رمضان",
    "وفيها توفي",
    "في عام ٢٠٠١",
    "وكان النيل",
    "بداية  النصّ، مصر 12.",
]

if __name__ == "__main__":
    model, tokenizer = load(ROOT / "model")
    rows = []
    with torch.no_grad():
        for text in TEXTS:
            ids = tokenizer.encode(text)
            logits, _ = model(torch.tensor([ids]))
            scores, top = logits[0, -1].topk(5)
            rows.append({"text": text, "ids": ids, "top": top.tolist(), "scores": scores.tolist()})
    path = ROOT / "tests" / "parity.json"
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(len(rows), "rows")
