# Contributing

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

To rebuild the model:

```bash
python scripts/prepare_data.py   # eight OpenITI books at pinned commits, each checked
python scripts/train.py          # about 50 minutes on two CPU cores; --resume goes on after a stop
python scripts/export.py         # int8 copy into model/
python scripts/evaluate.py
python scripts/make_parity.py    # what the browser engine must reproduce
```

After a new model, put the SHA-256 digests of `model/model.safetensors` and `model/tokenizer.json` in `web/weights.mjs`, then run `node --test tests/inference.test.mjs`.

Compare changes on the validation split. The test split is for the final report only.
