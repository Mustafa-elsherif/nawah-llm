# Architecture

```mermaid
flowchart LR
    T[Arabic text] --> B[Byte-level BPE, 4,096 tokens]
    B --> E[Embedding, 192 wide]
    E --> L[6 blocks]
    L --> N[RMSNorm]
    N --> O[Next-token scores, weights shared with the embedding]
    subgraph L[6 blocks]
        A[Attention: 6 heads, rotary positions] --> F[SwiGLU]
    end
```

| Choice | Reason |
|---|---|
| Bytes underneath the tokenizer | Every string survives a round trip, including diacritics and emoji |
| Rotary positions | No position weights to learn, and attention depends on distance only |
| Shared input and output weights | The vocabulary table holds 23% of all parameters, so a second copy would cost almost as much as two extra blocks |
| Splits by section | A section is kept whole, so no sentence is cut between training and test. Neighbouring sections can still fall on different sides, and the evaluation says so |
| Kneser-Ney baseline | It shows whether the neural model earns its cost |
| Bits per byte | Perplexity depends on the tokenizer. Bits per byte does not |

## Attention cache

Generation keeps the keys and values of earlier tokens and processes one new token at a time. When the window of 256 tokens is full, it restarts from the most recent half. Tests compare cached and full computation.

## Prompt lookup

Chronicles repeat names and formulas. `speculative.py` guesses the next tokens from an earlier match and checks them in one pass. The output equals plain greedy decoding, which a test verifies.
