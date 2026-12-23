from nawah.checkpoint import save
from nawah.cli import main
from nawah.model import Config, Nawah
from nawah.tokenizer import Tokenizer


def test_write_and_info(tmp_path, capsys):
    config = Config(vocab_size=257, context=16, width=16, layers=1, heads=2)
    save(tmp_path, Nawah(config), Tokenizer([]))
    base = ["--model", str(tmp_path)]
    assert main([*base, "write", "مصر", "--max-tokens", "4", "--seed", "1"]) == 0
    assert capsys.readouterr().out.startswith("مصر")
    assert main([*base, "info"]) == 0
    assert "parameters" in capsys.readouterr().out
