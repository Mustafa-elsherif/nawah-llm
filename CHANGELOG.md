# Changelog

## 0.2.0 - 2026-12-24

- Trained again, on eight histories of Egypt from the OpenITI corpus, three times the text of 0.1.0. The weights are now CC BY-NC-SA 4.0, for non-commercial use.
- `read_chronicles` reads OpenITI books; `train.py --resume` goes on after a stop; `make_parity.py` writes the cases the browser engine must reproduce.
- The page was rewritten around the chronicles, with a photograph of the Roda Nilometer and local typefaces.
- The question-answering experiment, which did not work, was removed with the text it belonged to. It remains in the history and in release 0.1.0.

## 0.1.0 - 2026-12-23

First release: tokenizer, transformer, training loop, sampling, prompt lookup, LoRA, int8 weights, baselines, evaluation and the trained model.
