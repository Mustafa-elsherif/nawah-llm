"""Write the int8 copy of the base model that ships in this repository."""

from pathlib import Path

from nawah.checkpoint import load, save

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    save(ROOT / "model", *load(ROOT / "runs" / "base"), int8=True)
