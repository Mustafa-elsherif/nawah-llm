# Nawah · نواة

A small Arabic language model, built from scratch, that writes in the voice of Egypt's chroniclers.

[![ci](https://github.com/Mustafa-elsherif/nawah-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/Mustafa-elsherif/nawah-llm/actions/workflows/ci.yml)
[![security](https://github.com/Mustafa-elsherif/nawah-llm/actions/workflows/security.yml/badge.svg)](https://github.com/Mustafa-elsherif/nawah-llm/actions/workflows/security.yml)
[![code](https://img.shields.io/badge/code-MIT-a3261b)](LICENSE)
[![weights](https://img.shields.io/badge/weights-CC%20BY--NC--SA%204.0-6e5a44)](model/README.md)

[**Try it in your browser**](https://mustafa-elsherif.github.io/nawah-llm/) · [Evaluation](docs/evaluation.md) · [Model card](docs/model_card.md) · [Data](docs/DATA.md)

![Inside the Roda Nilometer, beside the title of the page](docs/images/hero.webp)

*Nawah* (نواة) means a kernel or a seed. The model has 3.4 million parameters and learned from eight histories of Egypt, from Ibn Abd al-Hakam in the ninth century to al-Jabarti in the nineteenth: 3.5 million words. The tokenizer, transformer, training loop, sampling and int8 weights are all written here, in short tested files. The page runs the same weights in JavaScript, after checking their SHA-256, and nothing you type leaves your device.

**It invents history.** It produces the form of a chronicle, with years, sultans, deaths and the height of the Nile, and the events are made up. Do not take a fact from it.

## What it writes

An actual output for the prompt وفيها توفي الأمير ("and in that year died the emir"), seed 1, invented names included:

> وفيها توفي الأمير سيف الدين بيبرس بن عبد الله بن محمد بن عبد الله ابن السلطان الملك العادل أبو المظفر يوسف ابن السلطان صلاح الدين يوسف بن أيوب

![The page completing a line as a folio, with the opening in red](docs/images/folio.webp)

<p align="center"><img src="docs/images/phone.webp" width="300" alt="The page on a phone"></p>

## Results

On 582 sections it never saw (304,991 tokens):

![Closer to the chronicles than the best n-gram. Perplexity on held-out text. Shorter is better.](docs/diagrams/results.webp)

| Model | Perplexity | Bits per byte |
|---|---|---|
| Kneser-Ney 2-gram | 137.7 | 1.251 |
| Kneser-Ney 3-gram | 68.7 | 1.074 |
| Kneser-Ney 4-gram | 60.8 | 1.043 |
| **Nawah** | **57.4** | **1.029** |
| Nawah, int8 (3.5 MB) | 57.4 | 1.029 |

The margin over counting four-word patterns is **small, 6%**. Chronicles are formulaic and their authors copied one another: 5.5% of the tokens in the unseen sections already sit in a 12-token run of the training books. That is ground where n-grams do well. In Nawah's own writing the share is 0.7%, so it is not reciting. The [evaluation](docs/evaluation.md) has the details.

![Perplexity during training, and against n-gram baselines](docs/images/results.png)

## Run it

```bash
git clone https://github.com/Mustafa-elsherif/nawah-llm && cd nawah-llm
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install .
nawah write "ثم دخلت سنة" --seed 1 --max-tokens 60
```

Training it again took 90 minutes on two CPU cores that were also doing other work; the steps are in [CONTRIBUTING.md](CONTRIBUTING.md).

## What is inside

![How it works. Eight chronicles: 3.5 million words, from the ninth century to the nineteenth. Tokenizer: Byte-level BPE, written here. Transformer: Rotary positions, SwiGLU, RMSNorm. int8: 3.5 MB, with no loss of perplexity. Browser: The same weights, after their checksum.](docs/diagrams/how-it-works.webp)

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

نواة نموذج لغوي عربي صغير مبني من الصفر، تعلّم من ثمانية كتب في تاريخ مصر، من فتوح ابن عبد الحكم إلى عجائب الآثار للجبرتي، ويكتب بأسلوبها: السنين والسلاطين والوفيات ووفاء النيل. الأخبار التي يكتبها مخترعة، فلا تأخذ منه تاريخًا. تفوّقه على عدّ أنماط الكلمات صغير، نحو ٦٪، وهذا مكتوب بوضوح في التقييم. يعمل في المتصفح على جهازك.

## Credits

Text: the [OpenITI corpus](https://openiti.org), CC BY-NC-SA 4.0. Photograph: inside the Roda Nilometer by Roland Unger, CC BY-SA 3.0. Typefaces: Amiri and Reem Kufi, SIL Open Font License. See [CREDITS.md](CREDITS.md).

Code: MIT, Mustafa ElSherif. Weights: CC BY-NC-SA 4.0, for non-commercial use, because the training text is.
