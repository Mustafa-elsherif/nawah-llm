# Model card

| | |
|---|---|
| Type | Decoder-only transformer, base model |
| Parameters | 3,443,136 |
| Context | 256 tokens |
| Vocabulary | 4,096 byte-level BPE tokens |
| Training text | 9,499 Arabic passages, 1.78 million tokens |
| Training cost | 48 minutes on two CPU cores |
| Files | 3.5 MB with int8 weights |

**Data.** Passages of Arabic-SQuAD and ARCD, from Mozannar et al., *Neural Arabic Question Answering*, 2019, published in the [SOQAL repository](https://github.com/husseinmozannar/SOQAL). Most of the text is a machine translation of English Wikipedia, and the model imitates its style and its spacing errors.

**Meant for:** learning how a language model works, and small experiments on a laptop.

**Not meant for:** facts, advice, or answers for real users. It invents names, dates and events, and it has no safety training.

**Copying.** In 100 continuations of unseen passages, 0.12% of tokens sat inside a run of 12 tokens copied from training. Real unseen text scores 0.20% on the same measure, so the samples show no sign of memorised passages.
