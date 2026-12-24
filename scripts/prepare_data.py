"""Download the training text at pinned commits and verify every file.

Eight books by historians of Egypt, from the OpenITI corpus (CC BY-NC-SA 4.0), from the
conquest in the seventh century to Napoleon's in 1798. See docs/DATA.md.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

BOOKS = {
    "futuh": (
        "0275AH/bcd338b0a4d98cfda90ff189320ddc4142e0f992/data/0257IbnCabdHakam/0257IbnCabdHakam.FutuhMisr/"
        "0257IbnCabdHakam.FutuhMisr.Shamela0011404-ara1.completed",
        "dddd24486e40b85ff8d60e3c1ec23a65399e1578ab3aba386de7ffec24d3ee8b",
    ),
    "ifada": (
        "0650AH/5bb0f1f2827da43da64a2b8d6b05180bf722fca0/data/0629CabdLatifBaghdadi/"
        "0629CabdLatifBaghdadi.IfadaWaIctibar/0629CabdLatifBaghdadi.IfadaWaIctibar.Shamela0037031-ara1",
        "964beaa83594a83097dc3eff7f2240c06d43cc1ee998073a8d2513a0d4d4877b",
    ),
    "khitat": (
        "0850AH/c0fc55c9525a8eaf48adac0257c9c465181fa509/data/0845Maqrizi/0845Maqrizi.Mawaciz/"
        "0845Maqrizi.Mawaciz.MAB02082022-ara1.completed",
        "2262b8833a5fe81ebafe0699d025b57f9d48245b650f890d409447cbb727dffa",
    ),
    "suluk": (
        "0850AH/c0fc55c9525a8eaf48adac0257c9c465181fa509/data/0845Maqrizi/0845Maqrizi.Suluk/"
        "0845Maqrizi.Suluk.Shamela0006667-ara1.mARkdown",
        "9424a9e1342135efa01af93b63b826fee806690e214469380499f95498c04588",
    ),
    "ittiaz": (
        "0850AH/c0fc55c9525a8eaf48adac0257c9c465181fa509/data/0845Maqrizi/0845Maqrizi.ItticazHunafa/"
        "0845Maqrizi.ItticazHunafa.Shamela0000176-ara1.mARkdown",
        "cb2b6c6cd6b30dfd8485c0b86836ba21f5dfa7ee3381f45ccdf6f559e8be85df",
    ),
    "nujum": (
        "0875AH/84bcccb29e25e83b29d8a662c20a088d0d278a43/data/0874IbnTaghribirdi/"
        "0874IbnTaghribirdi.NujumZahira/0874IbnTaghribirdi.NujumZahira.Shamela0011988-ara1",
        "2f4e3bf503e84dd3fe741f75b2220ebd5cffb9cb8d798125404e822bd70305eb",
    ),
    "husn": (
        "0925AH/d09b86e88061df914c2ed4e0e5d733d339ce5381/data/0911Suyuti/0911Suyuti.HusnMuhadara/"
        "0911Suyuti.HusnMuhadara.Shamela0003283-ara1.completed",
        "e4c1c68da9edb0054dc459150e94000dd7d3ba852487797587b70ecd8d9fa462",
    ),
    "jabarti": (
        "1250AH/3a00e7f208446a7d10db06b476497aae8befa20d/data/1237Jabarti/1237Jabarti.CajaibAthar/"
        "1237Jabarti.CajaibAthar.JK000394-ara1.completed",
        "04e3266a28eeddf3a706011633355ce42b7e67e2c0fde6ce3a621bbf1704e551",
    ),
}
TARGET = Path(__file__).resolve().parent.parent / "data" / "books"


def main() -> int:
    TARGET.mkdir(parents=True, exist_ok=True)
    for name, (address, expected) in BOOKS.items():
        path = TARGET / f"{name}.txt"
        if not path.exists():
            partial = path.with_suffix(".part")
            url = f"https://raw.githubusercontent.com/OpenITI/{address}"
            urllib.request.urlretrieve(url, partial)
            partial.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            path.unlink()
            print(f"{name}: checksum mismatch, file removed", file=sys.stderr)
            return 1
        print(f"{name}: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
