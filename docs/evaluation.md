# Evaluation

Raw numbers: [`results.json`](results.json), [`qa_results.json`](qa_results.json) and [`training.json`](training.json).

Articles are assigned to a split by a hash of their title: 90% train, 5% validation, 5% test. The test split has 549 passages and 92,294 tokens. The checkpoint was chosen on validation.

## Predicting unseen text

| Model | Perplexity | Bits per byte |
|---|---|---|
| Kneser-Ney 2-gram | 165.8 | 1.325 |
| Kneser-Ney 3-gram | 108.2 | 1.215 |
| Kneser-Ney 4-gram | 107.7 | 1.213 |
| Nawah | 68.7 | 1.097 |
| Nawah, int8 | 68.7 | 1.097 |

All models use the same tokenizer and training text. The int8 weights are a quarter of the size with the same score to two decimals. They are expanded to floats when loaded, so they save disk space and not memory.

Validation loss was still falling slightly at the last step. More steps might help a little. More text would help more, since the gap between training and validation was growing.

## Question answering: did not work

The base model was fine-tuned with LoRA (294,912 trained weights, 900 steps) to answer a question about a passage, then tested on 1,610 unseen questions. Another 572 did not fit in the context.

| | Before | After |
|---|---|---|
| Token F1 | 0.1% | 1.7% |
| Exact answer | 0.0% | 0.6% |
| Answer is copied from the passage | 0.0% | 47.5% |

The model learned the form of the task: nearly half of its answers are phrases from the passage. It did not learn to pick the right phrase. A likely reason is size, since finding an answer needs attention patterns that a model this small, trained on this little text, may never develop. That was not tested. For answering questions, use retrieval and extraction as in [Isnad](https://github.com/Mustafa-elsherif/isnad).

## Limits

- One training run with one seed. The spread between runs is unknown.
- One source of text, mostly translated. Scores on native writing or dialects would be worse.
