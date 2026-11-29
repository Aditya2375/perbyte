# Perbyte

Why do language-model people report bits per byte instead of loss per token? A byte-level BPE tokenizer and an interpolated n-gram model, both written from scratch, are trained on public-domain text at six vocabulary sizes and scored both ways. **No neural network, no network access, zero runtime dependencies, runs in the browser.**

**Live:** https://aditya2375.github.io/perbyte/

![status](https://github.com/Aditya2375/perbyte/actions/workflows/ci.yml/badge.svg)

## What this is

[nanochat](https://github.com/karpathy/nanochat) (MIT, Copyright (c) 2025 Andrej Karpathy) is a minimal harness for training LLMs end to end, and it reports validation loss in bits per byte because that number does not depend on the tokenizer. Perbyte is an original, much smaller study of that one choice. It does not use nanochat's code, does not train a GPT, and says nothing about how a transformer behaves.

- **Tokenizer.** `docs/tok.js`: GPT-2 style pre-tokenisation (a word keeps its leading space), UTF-8 bytes, most-frequent-pair merging up to 1,024 times. Merge lists are nested, so one training gives every smaller vocabulary (256 bytes plus 0, 64, 128, 256, 512 or 1,024 merges).
- **Model.** `docs/lm.js`: bigram or trigram counts mixed with lower orders and a uniform floor. The mixing weights were fixed before any result and never tuned (trigram: 0.01 uniform, 0.04 unigram, 0.25 bigram, 0.70 trigram).
- **Text.** Dev: Alice's Adventures in Wonderland (Project Gutenberg #11), trained on the first 90%, scored on the last 10% (15,028 bytes). Held-out: the first 120,000 characters of A Christmas Carol (#46), scored with the same models. Both are public domain; headers and footers are removed.
- **Scores.** Loss per token: total negative log likelihood over the number of tokens. Bits per byte: the same total in bits over the number of UTF-8 bytes.

## Run it

Needs Node 20 or newer.

```bash
git clone https://github.com/Aditya2375/perbyte && cd perbyte
make test            # unit, parity locks, static checks
make serve           # http://localhost:8000
npm ci --ignore-scripts && npx playwright install chromium && make browser-test   # optional browser E2E
```

```js
import * as E from "./docs/eval.js";
const e = E.evaluate("dev", 256, 3);   // 256 merges, trigram, Alice validation text
console.log(e.tokens, e.perToken.toFixed(3), e.bpb.toFixed(3));   // 6850 3.240 2.131
```

## Results

Computed by `docs/eval.js`, locked in `tests/parity.mjs`, and recomputed live on the Results tab (a browser test compares every table to the Node numbers).

### Read this first: what is by construction

Loss per token rising when the vocabulary grows is close to arithmetic: fewer tokens carry the same information, so each is harder to predict. The finding is the size of the effect, which vocabulary each metric would pick, and how that pick moves with data and domain. The n-gram model is not a transformer, and the training text is 135 KB.

### 1. The same models, scored two ways

| Set | Model | Merges | Vocabulary | Tokens per byte | Nats per token | Bits per byte |
|---|---|---|---|---|---|---|
| Dev | bigram | 0 | 256 | 1 | 2.367 | 3.415 |
| Dev | bigram | 64 | 320 | 0.621 | 3.111 | 2.785 |
| Dev | bigram | 128 | 384 | 0.527 | 3.388 | 2.577 |
| Dev | bigram | 256 | 512 | 0.456 | 3.645 | 2.397 |
| Dev | bigram | 512 | 768 | 0.39 | 4.053 | 2.28 |
| Dev | bigram | 1024 | 1280 | 0.342 | 4.489 | 2.216 |
| Dev | trigram | 0 | 256 | 1 | 1.899 | 2.74 |
| Dev | trigram | 64 | 320 | 0.621 | 2.495 | 2.234 |
| Dev | trigram | 128 | 384 | 0.527 | 2.844 | 2.163 |
| Dev | trigram | 256 | 512 | 0.456 | 3.24 | 2.131 |
| Dev | trigram | 512 | 768 | 0.39 | 3.814 | 2.145 |
| Dev | trigram | 1024 | 1280 | 0.342 | 4.397 | 2.17 |
| Held-out | bigram | 0 | 256 | 1 | 2.663 | 3.843 |
| Held-out | bigram | 64 | 320 | 0.68 | 3.497 | 3.43 |
| Held-out | bigram | 128 | 384 | 0.585 | 3.921 | 3.309 |
| Held-out | bigram | 256 | 512 | 0.511 | 4.398 | 3.244 |
| Held-out | bigram | 512 | 768 | 0.451 | 4.991 | 3.25 |
| Held-out | bigram | 1024 | 1280 | 0.405 | 5.712 | 3.334 |
| Held-out | trigram | 0 | 256 | 1 | 2.314 | 3.338 |
| Held-out | trigram | 64 | 320 | 0.68 | 3.173 | 3.112 |
| Held-out | trigram | 128 | 384 | 0.585 | 3.732 | 3.149 |
| Held-out | trigram | 256 | 512 | 0.511 | 4.342 | 3.202 |
| Held-out | trigram | 512 | 768 | 0.451 | 5.043 | 3.285 |
| Held-out | trigram | 1024 | 1280 | 0.405 | 5.804 | 3.387 |

Nats per token rises with every extra merge on both sets and both models (for example dev trigram 1.899 to 4.397). Bits per byte falls first and, for the trigram, turns back up. On the held-out text the trigram at 1,024 merges (3.387) is worse than bytes only (3.338).

### 2. Which number of merges each metric picks

| Set | Model | Best by nats per token | Best by bits per byte | Worst by bits per byte |
|---|---|---|---|---|
| Dev | bigram | 0 | 1024 | 0 |
| Dev | trigram | 0 | 256 | 0 |
| Held-out | bigram | 0 | 256 | 0 |
| Held-out | trigram | 0 | 64 | 1024 |

Loss per token always picks bytes only. By bits per byte that is the worst choice on three of the four rows, and on the held-out trigram the largest vocabulary is the worst.

### 3. Training data size moves the best vocabulary (dev, bits per byte)

| Model | Training text | Best merges | 0 merges | 64 merges | 128 merges | 256 merges | 512 merges | 1024 merges |
|---|---|---|---|---|---|---|---|---|
| bigram | 33 KB | 256 | 3.508 | 2.975 | 2.874 | 2.833 | 2.867 | 3.004 |
| bigram | 67 KB | 512 | 3.474 | 2.893 | 2.72 | 2.621 | 2.591 | 2.615 |
| bigram | 135 KB | 1024 | 3.415 | 2.785 | 2.577 | 2.397 | 2.28 | 2.216 |
| trigram | 33 KB | 64 | 2.942 | 2.718 | 2.745 | 2.798 | 2.875 | 2.998 |
| trigram | 67 KB | 128 | 2.861 | 2.496 | 2.484 | 2.498 | 2.549 | 2.612 |
| trigram | 135 KB | 256 | 2.74 | 2.234 | 2.163 | 2.131 | 2.145 | 2.17 |

With more training text the best vocabulary gets larger, for both models. The tokenizer is retrained on each slice. This is the most useful row: there is no best vocabulary without saying how much data the model has seen.

### 4. Wrong way 1: divide by characters instead of bytes (dev, trigram)

| Merges | Bits per byte | Bits per character | Ratio |
|---|---|---|---|
| 0 | 2.74 | 2.864 | 1.05 |
| 64 | 2.234 | 2.335 | 1.05 |
| 128 | 2.163 | 2.261 | 1.05 |
| 256 | 2.131 | 2.227 | 1.05 |
| 512 | 2.145 | 2.243 | 1.05 |
| 1024 | 2.17 | 2.269 | 1.05 |

The dev text has curly quotes of three bytes each, so the denominators differ by about 4.6%. The ratio is the same at every vocabulary size, so within one text this mistake does not change a ranking, only the value. The held-out text is ASCII, where it changes nothing.

### 5. Wrong way 2: score on the training text (trigram, bits per byte)

| Merges | Validation text | Training text |
|---|---|---|
| 0 | 2.74 | 2.645 |
| 64 | 2.234 | 1.793 |
| 128 | 2.163 | 1.401 |
| 256 | 2.131 | 1.074 |
| 512 | 2.145 | 0.817 |
| 1024 | 2.17 | 0.636 |

Scored on its own training text, every extra merge looks better and the largest vocabulary scores 0.636 against 2.645 for bytes only. On unseen text the same models turn back up.

## Known limits

- The n-gram model puts probability on token sequences BPE would never produce for any text, so a bits-per-byte figure for a large vocabulary is an upper bound on what a proper code would use.
- 135 KB of training text, one author for the tokenizer, and fixed mixing weights I did not tune. Different weights could move the best vocabulary.
- Whether the same pattern holds for a transformer is not tested.
- The two "wrong way" tables measure the size of a mistake, they are not findings about models.

## Process notes

- The held-out text and the model weights were fixed before the first run; nothing was tuned on either set.
- Per-token loss rising with vocabulary size was predictable, and the README says so. The data-size result was not something I knew in advance.
- The Results tab is built the first time it is opened (a few seconds), because it trains three tokenizers.
- The tables above are generated from the same code as the parity locks, and the quickstart above was run.

## Layout

```
docs/     site: index.html, app.js, tok.js (BPE), lm.js (n-gram), eval.js, corpus.js (the two texts), rng.js, style.css
tests/    unit.mjs, parity.mjs, web.mjs, browser.mjs
```

## License

MIT, see `LICENSE`. Inspired by nanochat (MIT, Copyright (c) 2025 Andrej Karpathy). Perbyte uses none of its code. The two texts are public domain (Project Gutenberg #11 by Lewis Carroll, #46 by Charles Dickens).
