# Evaluation

Raw numbers: [`results.json`](results.json) and [`training.json`](training.json). Run `python scripts/evaluate.py` to repeat them.

Sections of the eight books are assigned to a split by a hash of the book and section number: about 90% train, 5% validation, 5% test. The test split has 582 sections and 304,991 tokens. The checkpoint was chosen on validation.

## Predicting unseen text

| Model | Perplexity | Bits per byte |
|---|---|---|
| Kneser-Ney 2-gram | 137.7 | 1.251 |
| Kneser-Ney 3-gram | 68.7 | 1.074 |
| Kneser-Ney 4-gram | 60.8 | 1.043 |
| Nawah | 57.4 | 1.029 |
| Nawah, int8 | 57.4 | 1.029 |

All models use the same tokenizer and training text. xz, a general compressor, needs 1.68 bits per byte on the test text alone.

**The gain over the 4-gram is small.** Its perplexity is 6% lower. On the encyclopedia passages that version 0.1.0 used, the gain was 36%. Two things changed: there is three times as much text, which helps counting, and the text repeats itself. Chronicles are full of fixed phrases, and later historians copied earlier ones.

**It had not finished learning.** Validation loss was still falling at the last step, from 3.903 to 3.890 over the final 200. A longer run would probably help, and was not tried.

The int8 weights are a quarter of the size (3.5 MB against 13.8 MB) with the same score to one decimal. They are expanded to floats when loaded, so they save disk space and not memory.

## Is it reciting?

The measure is the share of tokens that sit inside a run of 12 tokens found in the training text.

| Text | Share |
|---|---|
| 100 continuations of unseen sections, by Nawah | 0.7% |
| The unseen sections themselves | 5.5% |

The model copies far less than the historians did. The second row also says that the test is not fully independent of the training books, which flatters every model in the table, the n-grams most of all.

## Limits

- One training run with one seed. The spread between runs is unknown.
- Neighbouring sections of a book can fall in different splits, so the score is for new passages by known authors. A book by another historian would score worse.
- 661 stray HTML tags from one transcription (al-Nujum al-Zahira) stayed in the text, and the model can write one.
- No measure here says whether the text makes sense. It often drifts after a sentence or two.
