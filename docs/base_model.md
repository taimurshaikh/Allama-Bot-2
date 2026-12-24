# Choosing the base model (Dec 24, 2026)

**Decision: `google/gemma-4-31B` (pretrained, not instruct), fine-tuned with QLoRA
directly on the poetry set. No continued-pretraining (CPT) stage for now.**

This replaced the original plan (Llama 3.1 8B + 300M-token Urdu CPT + poetry SFT).
Everything below was measured on our own held-out poems; code and raw results are
in `eval/base_compare/`.

## 1. What we measured, and why

Two numbers, both free of any training:

1. **Tokenizer fertility**: how many tokens a model spends per Urdu word.
   Fewer tokens per word means more poetry per 2,048-token training window, per
   training dollar, and per second of generation. It also hints at how well the
   model's vocabulary "knows" Urdu.
2. **Zero-shot bits per character (bpc)** on the 2,331 held-out poems
   (`poetry_final/eval.jsonl.gz`, 1.02M characters, no overlap with training).
   We feed each poem to the untouched base model and ask: on average, how
   surprised was it by each next character? Lower = it already predicts real
   Urdu poetry better.

Why bits per *character* and not perplexity? Perplexity is per *token*, and the
models cut text into different tokens. Llama spends 3 tokens on a word that Gemma
covers in 1.5, so Llama's per-token loss looks deceptively low (each of its
tokens is an easier guess). Dividing the total surprise by the number of
characters puts every model on the same ruler:

```
bits/char = (sum over all predicted tokens of -log2 p(token)) / (number of characters)
```

Worked example with one 4-line ghazal fragment of 140 characters:

| Model | Tokens for the fragment | Avg loss per token (nats) | Total bits | Bits/char |
|---|---|---|---|---|
| Llama 3.1 8B | ~101 | 1.87 | 101 × 1.87 / ln 2 ≈ 273 | 273 / 140 ≈ **1.95** |
| Gemma 4 31B | ~51 | 2.72 | 51 × 2.72 / ln 2 ≈ 200 | 200 / 140 ≈ **1.43** |

Llama's per-token loss is *lower* (1.87 vs 2.72), yet it needs twice as many
tokens, so its total surprise is higher. Bits per character exposes that.

Each poem was cut at a line break to at most 2,000 characters so no tokenizer had
to truncate, and scored in the training format: `<doc start> poem <doc end>`.

## 2. Results

Ten base checkpoints, all scored in bf16 on Modal A100s (≈ $6 of GPU in total):

| Rank | Model | Size | Bits/char ↓ | Ghazal | Nazm | Tokens / word ↓ | Tokens / misra |
|---|---|---|---|---|---|---|---|
| 1 | **Gemma 4 31B** | 31B dense | **1.419** | 1.403 | 1.390 | 1.52 | 10.9 |
| 2 | Gemma 3 27B pt | 27B dense | 1.477 | 1.459 | 1.447 | 1.52 | 10.9 |
| 3 | Gemma 4 26B-A4B | 26B MoE, 4B active | 1.483 | 1.465 | 1.461 | 1.52 | 10.9 |
| 4 | Gemma 3 12B pt | 12B dense | 1.626 | 1.616 | 1.573 | 1.52 | 10.9 |
| 5 | Gemma 4 12B | 12B dense | 1.683 | 1.665 | 1.647 | 1.52 | 10.9 |
| 6 | Gemma 4 E4B | 8B (4B effective) | 1.716 | 1.712 | 1.650 | 1.52 | 10.9 |
| 7 | Qwen3.5 35B-A3B base | 36B MoE, 3B active | 1.767 | 1.765 | 1.686 | 1.93 | 14.1 |
| 8 | Llama 3.1 8B (old plan) | 8B dense | 1.960 | 1.962 | 1.866 | 3.05 | 22.9 |
| 9 | Qwen3 14B base | 15B dense | 2.068 | 2.059 | 1.937 | 2.97 | 22.3 |
| 10 | Qwen3.5 9B base | 10B dense | 2.375 | 2.383 | 2.194 | 1.93 | 14.1 |

Bits are a log scale, so small gaps are large: 1.42 vs 1.96 bpc means Gemma 4 31B
assigns the true next character about 2^0.54 ≈ 1.45× higher probability on
average than Llama 3.1 8B.

```
bits/char (lower is better)
Gemma 4 31B      ██████████████▏              1.42
Gemma 3 27B      ██████████████▊              1.48
Gemma 4 26B-A4B  ██████████████▊              1.48
Gemma 3 12B      ████████████████▎            1.63
Gemma 4 12B      ████████████████▊            1.68
Gemma 4 E4B      █████████████████▏           1.72
Qwen3.5 35B-A3B  █████████████████▋           1.77
Llama 3.1 8B     ███████████████████▌         1.96
Qwen3 14B        ████████████████████▋        2.07
Qwen3.5 9B       ███████████████████████▊     2.38
```

Tokenizer details (`results/fertility.json`): Gemma's 262K vocabulary splits only
6% of Urdu words into 3+ tokens (Llama: 58%) and has a single token for every Urdu
letter. Llama needs two byte-level tokens for six common letters (ڈ ڑ ں ہ ے ۓ),
which is why the old plan trained Llama's embeddings in full.

### Samples

Every model also continued a few famous openings (same seed, temperature 0.8;
in `results/<model>.json`). Patterns:

* **Llama 3.1 8B** loops (repeats the prompt line 3-4 times) and drifts into
  prose-like lines with broken grammar.
* **Gemma 3 27B / Gemma 4 31B** often complete famous couplets correctly
  (`دل ناداں تجھے ہوا کیا ہے` → `آخر اس درد کی دوا کیا ہے`), keep radif and
  qafiya for a few lines, then wander into web-page habits: a poet's name in
  brackets, commentary, or prose. That is exactly what fine-tuning fixes: the
  language is there, the *format* is not.

## 3. Caveats

* **Memorization.** Rekhta poems are on the open web, so all these models have
  likely seen some eval poems in pretraining, and bigger models memorize more.
  Part of the 31B's lead is recall, not skill. Fine-tuning results (eval loss and
  the playground's copy check) are the real test.
* **Zero-shot is a proxy.** It predicts how much a model already knows; it does
  not guarantee the ranking after fine-tuning. The gaps here are big enough that
  a reversal between Gemma and Llama/Qwen is unlikely.
* **The MoE models were not tried for training.** Gemma 4 26B-A4B scores close to
  the 31B at a fraction of the compute per token, but QLoRA on MoE experts is
  less mature in Unsloth/bitsandbytes. It is the first thing to try if the 31B
  is too slow or too expensive.

## 4. What this changes

| | Old plan | New plan |
|---|---|---|
| Base | Llama 3.1 8B | **Gemma 4 31B** |
| Stage 1 | 300M-token Urdu CPT (~$70, 25-30 h) | **dropped** (base already strong in Urdu; revisit if the fine-tune shows grammar errors) |
| Stage 2 | poetry SFT on the CPT model | poetry SFT straight on the base |
| Poetry set size | 37.0M Llama tokens | **≈ 18.6M Gemma tokens** (same text, half the tokens) |
| Embeddings | trained in full (Urdu letters split) | frozen (Urdu already well covered) |
| Compute | rented A100 + shell script | Modal (`cloud/app.py`), weights cached on a volume |

Cost estimate for the fine-tune (2 epochs ≈ 37M Gemma tokens on one H100 at
Modal's ≈ $3.95/h): the smoke test measures the real throughput; see
`docs/training.md` §6 for the measured numbers.

## 5. Reproduce

```bash
python eval/base_compare/fertility.py --eval-file data/dist/poetry_final/eval.jsonl.gz   # CPU, ~3 min
# Modal (volume "allama-bot" with /data/poetry_final/eval.jsonl.gz):
modal run --detach eval/base_compare/modal_compare.py --step download
modal run --detach eval/base_compare/modal_compare.py --step score
```

Published benchmarks agree with the ranking: on UrduMMLU, Gemma 4 31B scores
76.5 vs Llama 3.1 8B's 43.4; on MMLU-ProX Urdu, Gemma 3 27B 56.7 vs Llama 3.1 8B
14.2; on UrBLiMP (Urdu grammar, base models) Gemma 3 12B/27B score 92.7/92.4 vs
Llama 3 8B's 90.7.
