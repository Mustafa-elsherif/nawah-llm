# Data

Eight books by historians of Egypt, as transcribed by the [Open Islamicate Texts Initiative](https://openiti.org) (OpenITI). `scripts/prepare_data.py` downloads each one from a pinned commit and refuses it if its SHA-256 differs.

| Book | Author, year of death | Sections | Words |
|---|---|---|---|
| Futuh Misr (فتوح مصر) | Ibn Abd al-Hakam, 871 | 189 | 93,279 |
| Al-Ifada wa-l-I'tibar (الإفادة والاعتبار) | Abd al-Latif al-Baghdadi, 1231 | 11 | 18,556 |
| Al-Mawa'iz wa-l-I'tibar, the Khitat (المواعظ والاعتبار) | al-Maqrizi, 1442 | 1,704 | 680,548 |
| Al-Suluk (السلوك) | al-Maqrizi, 1442 | 3,030 | 823,135 |
| Itti'az al-Hunafa (اتعاظ الحنفا) | al-Maqrizi, 1442 | 213 | 184,606 |
| Al-Nujum al-Zahira (النجوم الزاهرة) | Ibn Taghribirdi, 1470 | 3,226 | 1,298,833 |
| Husn al-Muhadara (حسن المحاضرة) | al-Suyuti, 1505 | 1,891 | 216,362 |
| Aja'ib al-Athar (عجائب الآثار) | al-Jabarti, about 1825 | 1,046 | 508,913 |

**Cleaning.** Page numbers, manuscript milestones, footnote marks and OpenITI's markup are removed. Each heading starts a new section. Spelling is left as the transcribers wrote it, including the final ى for ي in some books.

**Split.** A section goes to a split by a hash of its book and number: 10,178 for training (3.49 million words), 550 for validation and 582 for the test. Neighbouring sections of the same book can land in different splits, so the test measures new passages by known authors, not a new author. The historians also copy from one another: a passage in the test may be retold in a training book.

**Licence.** OpenITI texts are [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). They are not in this repository. The weights in `model/` were trained on them and are shared under the same licence, for non-commercial use. The code is MIT.

**Citation.** Nigst, Romanov, Savant, Seydi and Verkinderen, *OpenITI: a Machine-Readable Corpus of Islamicate Texts*, Zenodo, [doi:10.5281/zenodo.3082463](https://doi.org/10.5281/zenodo.3082463).
