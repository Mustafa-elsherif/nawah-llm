# Model card

| | |
|---|---|
| Type | Decoder-only transformer, base model |
| Parameters | 3,443,136 |
| Context | 256 tokens |
| Vocabulary | 4,096 byte-level BPE tokens |
| Training text | 10,178 sections of eight histories of Egypt, 3.49 million words, 5.86 million tokens |
| Training cost | 2,600 steps, 90 minutes on two shared CPU cores, with one restart from a checkpoint |
| Files | 3.5 MB with int8 weights |
| Licence | Code MIT; weights CC BY-NC-SA 4.0 |

**Data.** OpenITI transcriptions of books by Ibn Abd al-Hakam, Abd al-Latif al-Baghdadi, al-Maqrizi, Ibn Taghribirdi, al-Suyuti and al-Jabarti. See [DATA.md](DATA.md).

**Meant for:** learning how a language model works, small experiments on a laptop, and playing with a historical style.

**Not meant for:** facts, history homework, religious or legal questions, or answers for real users. It invents names, dates and events in a style that sounds authoritative, and it has no safety training. Do not present its text as a quotation from a real chronicle.

**Voice of its time.** The books were written between the ninth and nineteenth centuries and carry the views of their authors about peoples, faiths and women. The model can repeat them.

**Copying.** In 100 continuations of unseen sections, 0.7% of tokens sat inside a run of 12 tokens copied from training. Real unseen text scores 5.5% on the same measure.

**Known faults.** Repeats itself when always taking the likeliest token; drifts after a sentence or two; can write a stray `</span>` left in one transcription.
