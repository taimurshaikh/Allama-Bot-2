# v0: A pre-LLM Urdu poetry generator (char-level LSTM)

Before Phase 1's QLoRA continued-pretraining + SFT stack, ship a **v0
baseline** built the way this kind of project would have been built circa
2015: a character-level LSTM trained from scratch on the poetry corpus we
already have. No tokenizer, no pretrained weights, no chat framing — just a
small recurrent network learning to predict the next Urdu character.

This mirrors the project's own ethos at 1/1000th the scale: v0 is a tiny
**foundation model for Urdu poetry** (unconditional, free-range generation),
not a poet-conditioned or theme-conditioned generator. That keeps it a fair,
legible baseline to compare Phase 1 against later ("did $200 of continued
pretraining actually beat a laptop-trained LSTM?").

Not building: word-level models, attention/Transformer variants, poet or
theme conditioning, a training-format changing anything in `data/cleaning/`.
This is a self-contained side pipeline.

## 1. Why char-level, and a refresher on how it works

**The task.** A language model's job is to estimate `P(next token | previous
tokens)`. Char-RNNs pick the smallest reasonable unit — a single Unicode
character — as the token. That has three consequences that matter for us:

- **No vocabulary-design problem.** Word-level models need a fixed
  vocabulary; rare words become `<unk>` or blow up vocab size. Character
  vocab is just "every symbol that appears in the corpus" — for Urdu that's
  ~80-120 symbols (letters, diacritics, digits, punctuation, whitespace).
  Trivial to build, no `<unk>` problem.
- **Data-efficient in the way we need.** 1,314 ghazals is a thin corpus in
  *word* terms (vocab would be huge and sparse relative to example count),
  but it's a few million *characters* — plenty for a small LSTM to pick up on
  local structure: letter sequences, word shapes, line rhythm, end-of-line
  rhyme (radif/qaafiyaa), and roughly where the poem should end.
- **It genuinely won't understand semantics.** A char-RNN has no concept of
  "words" as discrete objects, let alone meaning. It will learn what Urdu
  poetry *looks and sounds like* — plausible words, rhyming line endings,
  couplet rhythm — without any coherent theme across lines. That's expected
  and is exactly what made 2015-era char-rnn demos (Karpathy's Shakespeare /
  Linux kernel generator) charming rather than useful: locally fluent,
  globally nonsensical. Set that expectation going in.

**The model.** An LSTM (Long Short-Term Memory network) is a recurrent
network with a gating mechanism (input/forget/output gates) that lets it
carry information across many timesteps without the vanishing-gradient
problem plain RNNs have. Concretely, at each character position it:

1. Looks up an embedding vector for the current character.
2. Updates its hidden state (and cell state — the part the gates protect)
   using that embedding plus the previous hidden state.
3. Projects the hidden state to a distribution over the next character via a
   linear layer + softmax.

Stacking 2-3 LSTM layers lets later layers operate on more abstract
representations of "what's happened so far in this poem" than raw characters.

**Training objective.** Standard next-token cross-entropy: for every position
`t` in a training sequence, penalize the model for how much probability mass
it put on the wrong character at `t+1`. This is teacher-forced (the model
always sees the *true* previous characters during training, not its own
generations) — the same setup used for GPT-style models, just at char
granularity and orders of magnitude smaller.

**Sampling.** At generation time there's no ground truth to feed in, so the
model's own output at step `t` becomes its input at step `t+1`. Sampling
temperature controls how greedy vs. random this is (temperature → 0 is
argmax/greedy and tends to loop; temperature ~0.7-1.0 gives varied but still
locally coherent output; too high degenerates into noise).

## 2. Data

**Source:** `data/raw/poetry/ghazals_rekhta.jsonl` only (1,314 records,
schema `{poet, form, text}`). `rekhta_hf.jsonl` is dropped — per
`docs/status.md`, packaging dedup already found it's byte-identical `text` to
`ghazals_rekhta.jsonl`, just different poet-name formatting. No point
training on the same poems twice.

**No conditioning.** We discard the `poet` and `form` fields for v0 — training
input is just the raw `text` of each poem, one poem = one training document.
This is the "foundation model, not steerable" framing carried down to v0
scale.

**Normalization — reuse, don't reinvent.** Run every poem through the
existing `data/cleaning/normalize_text.py:normalize_document`, same as the
real pipeline, with `strip_diacritics=False`. The cleaning pipeline already
special-cases poetry to *keep* diacritics (see
`resolve_strip_diacritics`) because they encode pronunciation and meter —
exactly the signal a char-RNN needs to learn rhyme and rhythm. This also
canonicalizes Arabic→Urdu letterforms, unifies digits, and collapses stray
whitespace, so the model isn't wasting capacity on orthographic noise that
isn't real variation.

**Document boundaries.** Each poem is one sequence, with explicit start/end
markers (`<BOS>` / `<EOS>`) inserted around it before windowing. The model
needs to learn "a ghazal ends here" as a real signal, not an artifact of file
concatenation.

**Split.** 90/10 train/val, split **by poem** (shuffle poem list, not lines)
so no ghazal's back half leaks into validation via a sliding window.

**Scale check:** 1,314 poems, ~517K word-tokens per the existing token stats
→ roughly 2-3M characters once you count Urdu letters + spaces + diacritics.
Comparable order of magnitude to the classic char-rnn demo corpora. Should
comfortably train in one sitting on CPU or a small GPU.

## 3. Vocabulary

Build the character set directly from the normalized corpus (not from a
Unicode block table) — this stays small and exactly matches what's actually
present. Vocabulary = all distinct characters appearing in normalized poem
text (Urdu letters, diacritics, Urdu digits, Urdu/Latin punctuation left over
from source formatting, `\n`) plus three special symbols: `<PAD>`, `<BOS>`,
`<EOS>`. Save the resulting `char → id` mapping to disk alongside the model
checkpoint — generation is meaningless without the exact vocab used in
training.

## 4. Windowing and batching

Each `<BOS> poem text <EOS>` sequence is chunked into fixed-length training
windows (e.g. 128-256 characters) with the target sequence being the input
shifted by one character. Short poems that don't fill a window are padded
(and padded positions excluded from the loss via a mask). Windows are shuffled
across poems each epoch — this is standard char-RNN batching, not full
back-prop-through-an-entire-poem, which would be memory-heavy and mostly
unnecessary since ghazal structure is fairly local (couplet-scale, not
whole-poem-scale).

## 5. Model spec (starting point, tune from here)

| Component | Value |
| --- | --- |
| Embedding dim | 128 |
| LSTM layers | 2-3, hidden size 512 |
| Dropout | 0.2-0.3 (between LSTM layers, and before output projection) |
| Output head | Linear(hidden → vocab) + softmax (via `CrossEntropyLoss`, no explicit softmax needed) |
| Sequence length | 128-256 chars |
| Batch size | 64-128 windows |
| Optimizer | Adam, lr ~2e-3 with decay or `ReduceLROnPlateau` on val loss |
| Regularization | Gradient clipping (norm ~5) — standard for RNNs, prevents exploding gradients |
| Epochs | Until val loss stops improving (early stopping); expect well under an hour on this data size |

This is intentionally the "small enough to iterate on a laptop" end of the
LSTM range — the whole point of v0 is fast, cheap, legible.

## 6. Generation

Autoregressive sampling starting from a `<BOS>` token (or a user-supplied
prefix, character-encoded): feed the hidden state forward, sample the next
character from the softmax distribution (temperature-scaled, optional top-k),
append, repeat until `<EOS>` or a max-length cutoff. No conditioning inputs —
every sample is the model's free-range idea of "an Urdu ghazal."

## 7. Evaluation

- **Quantitative:** validation cross-entropy / perplexity — the standard
  char-LM signal, cheap to track per epoch, useful for catching
  under/overfitting.
- **Qualitative (the one that actually matters for poetry):** read the
  samples. Look for: plausible Urdu word shapes, consistent line breaks,
  *some* end-of-line rhyme echo, poem-length sequences that actually stop
  near `<EOS>` rather than rambling. Do **not** expect thematic coherence —
  that's a known, acceptable limitation of this architecture, not a bug to
  chase.
- **As a baseline:** keep a handful of generated samples on file so that when
  Phase 1's LLM-based model exists, there's a direct "here's what a
  from-scratch LSTM produced vs. what continued-pretrained Llama 3.1
  produces" comparison.

## 8. Where this lives in the repo

Per `README.md`, `scripts/` is already reserved for the training stage, so
v0 goes there rather than as a new top-level directory:

```
scripts/
  lstm_poetry/
    dataset.py       # load ghazals_rekhta.jsonl, normalize, build vocab, windowing
    model.py          # CharLSTM (embedding -> LSTM stack -> linear head)
    train.py          # training loop, checkpointing, val-loss tracking
    generate.py        # load checkpoint, sample poems
    vocab.json          # (generated) char<->id mapping, saved with checkpoints
```

New dependency: `torch` (not currently in `requirements.txt`, which only
covers the data pipeline). Add it as its own line so it's clear it's specific
to this training stage, not the data pipeline.

Checkpoints and generated-sample logs are run artifacts, not corpus data —
they don't belong under `data/`. A `runs/` or `scripts/lstm_poetry/runs/`
directory (gitignored) is the natural home, same spirit as `data/dist/` being
excluded from git.

## 9. Implementation task list

1. `scripts/lstm_poetry/dataset.py` — load + normalize poems, build/save
   vocab, produce windowed `(input, target)` tensors, train/val split by poem.
2. `scripts/lstm_poetry/model.py` — `CharLSTM` module per the spec above.
3. `scripts/lstm_poetry/train.py` — training loop with gradient clipping,
   val-loss checkpointing, periodic sample generation during training (nice
   for watching it go from noise → plausible Urdu → decent couplets).
4. `scripts/lstm_poetry/generate.py` — standalone sampling script (temperature
   / top-k flags, optional prefix, `--n-samples`).
5. Add `torch` to `requirements.txt` (or a separate `requirements-lstm.txt` if
   we don't want to force a heavy dependency on people only running the data
   pipeline).
6. Train, read the output, tune hyperparameters from there (this is normal —
   expect at least one pass of "loss looks fine but output looks off, adjust
   dropout/lr/seq-len").
7. Save a handful of representative generated samples into the repo (e.g.
   `docs/v0-lstm-samples.md`) as the recorded baseline for future comparison.
