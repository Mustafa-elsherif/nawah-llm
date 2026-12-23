# Nawah · نواة

[**Live Arabic demo**](https://mustafa-elsherif.github.io/nawah-llm/) · [Release files](https://github.com/Mustafa-elsherif/nawah-llm/releases) · [Private security reports](https://github.com/Mustafa-elsherif/nawah-llm/security/advisories/new)

جرّب توليد نص عربي على جهازك، وغيّر تنوع الكلمات وطول النص. النموذج قد يختلق معلومات.

The browser downloads the published int8 checkpoint and tokenizer, checks their SHA-256 digests and runs the six transformer layers in a worker. The live site also shows the five most likely first tokens before sampling. The v0.1.0 download predates this visualization. Greedy mode is deterministic. Higher diversity samples from the top 20 candidates. The prompt and output share a 256-token context. No inference service or key is needed.

![Live browser interface](docs/images/live.png)

A small Arabic language model built from scratch: tokenizer, transformer, training, fine-tuning and int8 weights.

[![ci](https://github.com/Mustafa-elsherif/nawah-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/Mustafa-elsherif/nawah-llm/actions/workflows/ci.yml)
[![security](https://github.com/Mustafa-elsherif/nawah-llm/actions/workflows/security.yml/badge.svg)](https://github.com/Mustafa-elsherif/nawah-llm/actions/workflows/security.yml)
[![licence](https://img.shields.io/badge/licence-MIT-9c3d1b)](LICENSE)

Nawah has 3.4 million parameters and was trained in 48 minutes on two CPU cores. The trained model is in this repository and takes 3.5 MB. It is made for reading, running and changing, so every part is short and tested.

It writes Arabic that sounds like an encyclopedia and is often untrue. It is not a chatbot.

## Try it

```bash
git clone https://github.com/Mustafa-elsherif/nawah-llm && cd nawah-llm
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install .
nawah write "تقع مدينة القاهرة" --seed 1 --max-tokens 50
```

An actual output, invented content included:

> تقع مدينة القاهرة ، التي تدعم العديد من المدن اليونانية ، التي تنطوي على أن هناك بعض المنظمات التي لم تكن شديدة . كانت هذه المنطقة نفسها شائعة جد ا ، وكان هناك اختلافات في السجيرات والآباء

## Results

![Perplexity during training, and against n-gram baselines](docs/images/results.png)

On unseen articles, Nawah's perplexity is 36% lower than that of the best n-gram model trained on the same text. Packing the weights as int8 cuts the file to a quarter with no measurable loss.

Fine-tuning for question answering **did not work**: token F1 reached only 1.7%. The model learned to copy phrases from the passage, but not the right ones. [The evaluation](docs/evaluation.md) has the details.

## What is inside

| Part | File |
|---|---|
| Byte-level BPE tokenizer | [`tokenizer.py`](src/nawah/tokenizer.py) |
| Transformer: rotary positions, SwiGLU, RMSNorm, attention cache | [`model.py`](src/nawah/model.py) |
| Sampling with temperature, top-k and top-p | [`generate.py`](src/nawah/generate.py) |
| Prompt lookup: fewer model calls, same output | [`speculative.py`](src/nawah/speculative.py) |
| LoRA adapters that merge into the weights | [`lora.py`](src/nawah/lora.py) |
| int8 weights | [`quantize.py`](src/nawah/quantize.py) |
| Kneser-Ney baseline | [`ngram.py`](src/nawah/ngram.py) |
| Check for copied training text | [`memorization.py`](src/nawah/memorization.py) |

The [design notes](docs/architecture.md) explain the choices. To train it yourself, follow [CONTRIBUTING.md](CONTRIBUTING.md).

## بالعربية

نواة نموذج لغوي عربي صغير مبني من الصفر لأغراض التعلم والتجربة. يكتب نصا يشبه أسلوب الموسوعات، لكنه يخترع المعلومات، فلا تعتمد عليه في أي حقيقة.

## Licence

MIT. The training text belongs to its authors and is credited in the [model card](docs/model_card.md).
