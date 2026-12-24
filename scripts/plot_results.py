"""Draw the README chart from the recorded training history and results."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DOCS = Path(__file__).resolve().parent.parent / "docs"


def main() -> None:
    history = json.loads((DOCS / "training.json").read_text())
    models = json.loads((DOCS / "results.json").read_text())["models"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")

    steps = [h["step"] for h in history]
    for key, label, color in (("train", "Training", "#d3a07a"), ("valid", "Unseen", "#a3261b")):
        values = [math.exp(h[key]) for h in history]
        left.plot(steps, values, color=color, linewidth=2)
        left.annotate(
            label,
            (steps[-1], values[-1]),
            (6, 0),
            textcoords="offset points",
            color=color,
            va="center",
        )
    left.set_title("Perplexity during training", loc="left", fontsize=10)
    left.set_yscale("log")
    left.set_yticks([50, 100, 200, 400], ["50", "100", "200", "400"])
    left.minorticks_off()
    left.set_xlim(0, steps[-1] * 1.22)
    left.set_xlabel("Step")

    names = ["Kneser-Ney 2-gram", "Kneser-Ney 3-gram", "Kneser-Ney 4-gram", "Nawah"]
    values = [models[n]["perplexity"] for n in names]
    bars = right.barh(names, values, color=["#d8d2cc"] * 3 + ["#a3261b"], height=0.6)
    right.bar_label(bars, fmt="%.0f", padding=4)
    right.set_title("Test perplexity, lower is better", loc="left", fontsize=10)
    right.invert_yaxis()
    right.set_xticks([])
    right.tick_params(axis="y", length=0)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    right.spines[["bottom", "left"]].set_visible(False)
    fig.savefig(DOCS / "images" / "results.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
