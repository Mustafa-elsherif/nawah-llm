# Contributing

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

To rebuild the model:

```bash
python scripts/prepare_data.py
python scripts/train.py          # about 50 minutes on two CPU cores
python scripts/evaluate.py
python scripts/finetune.py
python scripts/evaluate_qa.py
```

Compare changes on the validation split. The test split is for the final report only.
