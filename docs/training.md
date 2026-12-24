# Training and evaluation (Phase 1)

This is the guide to everything between "datasets built" and "model passes the
blind test": how the data is formatted, what the fine-tune does and why its
settings are what they are, how to run it on Modal, how to look at the outputs,
and what it costs.

Code: `training/` (data prep, training, merge), `configs/` (one YAML per run),
`cloud/app.py` (Modal: every GPU step and the playground), `eval/` (prompts,
generation, metrics, A/B, playground). Why Gemma 4 31B: `docs/base_model.md`.

## 1. The big picture

```
        ┌──────────────────────────────────┐
        │ Gemma 4 31B, pretrained base      │  google/gemma-4-31B
        │ (best zero-shot Urdu poetry of    │  1.42 bits/char on held-out poems
        │  10 open models; docs/base_model) │
        └────────────────┬─────────────────┘
                         │  Poetry fine-tune: 18.66M tokens of whole poems, 2 epochs
                         │  QLoRA r=64 on all linear layers, frozen NF4 base
                         ▼
        ┌──────────────────────────────────┐
        │ Allama-Bot Poetry Base v1         │  outputs/sft/adapter (+ optional merge)
        │ (completion model)                │
        └────────────────┬─────────────────┘
                         │  playground (hands-on), perplexity, auto metrics,
                         ▼  blind A/B vs base Gemma (bar: 60%)
```

The objective is plain **next-token prediction with loss on every token**. No
chat template, no prompt masking. "SFT" here just means "language modeling on
poems only". The model learns the *shape* of Urdu poetry: misras, couplets,
radif, qafiya, meter, the maqta with the takhallus, and when a poem ends.

**Why no continued-pretraining (CPT) stage any more?** The old plan spent ~$70
teaching Llama 3.1 8B Urdu prose first, because Llama barely knew Urdu (1.96
bits/char, 3 tokens per word). Gemma 4 31B already predicts held-out poems far
better (1.42) and its tokenizer covers Urdu natively, so the poetry fine-tune
can go straight on the base. The 300M-token CPT corpus is still built
(`docs/cleaning.md`) and the training code can run it with a config, if the
fine-tuned model shows grammar or vocabulary errors.

## 2. Data format

### 2.1 One document = one training example

Every document (a poem, a Wikipedia article, a news story) becomes:

```
<bos> غم جب ان کا دیا ہوا غم ہے \n حیف اس آنکھ پر جو پر نم ہے \n ... <eos>
  BOS              misra 1                       misra 2               EOS
```

This one choice gives the two inference modes from `docs/phase1.md` for free:

| You give the model | It has learned that this means | So it |
| --- | --- | --- |
| `BOS` only (empty prompt) | a new document starts here | writes a poem from its opening (matla) |
| `BOS` + 1-2 misras + `\n` | a poem is underway | continues it, keeping radif/qafiya |
| (during generation) | `EOS` = the poem is finished | stops by itself after the maqta |

### 2.2 Long documents are split at line breaks

The context window is 2,048 Gemma tokens (about 5,600 Urdu characters). Almost
every poem is far shorter (median 147 tokens, p99 493); only 3 long nazms hit
the limit. They are
cut into chunks of at most 2,048 tokens, **right after a newline** so a chunk
never starts mid-misra:

```
long nazm:   BOS l1 \n l2 \n l3 \n ... l60 \n l61 \n ... l95 EOS
                                          ▲ cut after the last \n that fits
chunk 1:     BOS l1 \n l2 \n ... l60 \n            ← has BOS, no EOS
chunk 2:     l61 \n ... l95 EOS                    ← no BOS, has EOS
```

Only the first chunk keeps BOS and only the last keeps EOS, so the model never
sees a fake "poem starts here" or "poem ends here". (`training/data.py:split_ids`,
tested in `tests/training/test_data.py`.) Gemma has a real `<bos>`; for a
BOS-less tokenizer such as Qwen's, `<|endoftext|>` doubles as the start marker
(`eval/modeling.py:doc_markers`), which is how those models separate
pretraining documents.

### 2.3 Packing: many short poems per 2,048-token row

A GPU step processes fixed-size rows. If each 300-token poem got its own
2,048-token row, 85% of the compute would be padding. Instead the trainer packs
chunks into rows with **best-fit decreasing** (BFD) bin packing:

```
row 1: [poem 17: 1,402 tok][poem 3: 610 tok][pad 36]
row 2: [poem 9: 988][poem 44: 702][poem 2: 351][pad 7]
row 3: [poem 5: 512][poem 81: 497][poem 12: 503][poem 30: 520][pad 16]
```

Packing has a classic side effect: tokens of poem 44 could "see" poem 9
through attention. We turn that off. TRL records each chunk's length
(`seq_lengths`) and Unsloth uses variable-length attention kernels so each poem
attends only to itself (`padding_free: true` in the configs). Because every
chunk already fits in 2,048 tokens, BFD never truncates anything.

### 2.4 What the prepared data looks like

`python -m training.prepare_data --config configs/sft_poetry.yaml` tokenizes
once on CPU and saves HF datasets to `data/prepared/sft/`. Measured with the
Gemma 4 tokenizer (Dec 24):

| Set | Chunks | Tokens | Median / p99 length | Steps/epoch |
| --- | ---: | ---: | ---: | ---: |
| Poetry train | 117,692 | 18,659,866 | 147 / 493 | ~291 (65K tokens/step) |
| Poetry eval | 2,334 | 379,411 | 149 / 510 | eval only |

Train tokens by source: Rekhta crawl ghazals 11.7M, Rekhta crawl nazms 2.5M,
web-mined verse 1.9M, Pranjalya ghazals 1.6M, Pranjalya nazms 0.6M, others 0.4M.

### 2.5 Why the tokenizer matters

Gemma's 262K-token vocabulary was built for many scripts, Urdu included:

| Tokenizer | Tokens per Urdu word | Tokens per misra | Words split into 3+ tokens |
| --- | ---: | ---: | ---: |
| Gemma 4 / Gemma 3 | **1.52** | **10.9** | 6% |
| Qwen3.5 | 1.93 | 14.1 | 20% |
| Llama 3.1 (old plan) | 3.05 | 22.9 | 58% |

The same 12M words of poetry are 37M Llama tokens but only 18.7M Gemma tokens.
Consequences: half the training compute per epoch, twice as much poem fits in a
2,048-token window, generation is twice as fast per word, and the embedding
matrix does not need retraining (the old plan trained Llama's embeddings in
full because six common Urdu letters cost two byte tokens each).

## 3. QLoRA in one page

Gemma 4 31B in bf16 is 62 GB of weights; full fine-tuning needs ~4x that again
for gradients and optimizer state. QLoRA avoids almost all of it:

```
                 frozen, 4-bit NF4 (~18 GB in all)    trainable, bf16
 x ──► [ W (5376 x 5376) ] ───────────────┐
  │                                        (+) ──► y
  └──► [ A (5376 x r) ] ─► [ B (r x 5376) ] ┘ × alpha / r
```

* The base weights `W` are quantized to 4 bits and never change. Unsloth loads a
  pre-quantized copy (`unsloth/gemma-4-31B-unsloth-bnb-4bit`) of the same weights.
* Each linear layer of the language model gets a low-rank side path `B·A` with
  rank `r`. Only `A` and `B` train. With r=64 on all 7 linear layer types:
  **489.7M trainable parameters, 1.54% of 31.8B**. The vision and audio towers
  of the checkpoint get no adapters and are never used.
* After training, `B·A·scale` can be added into a bf16 copy of `W`
  (`training/merge.py`), giving an ordinary checkpoint. For trying the model this
  is unnecessary: the playground and `eval/generate.py` load base + adapter.

## 4. The fine-tune

Config: `configs/sft_poetry.yaml`. Smoke version: `configs/smoke_sft.yaml`
(2,000 poems, 20 steps, same model and settings).

| Setting | Value | Why |
| --- | --- | --- |
| Base | `google/gemma-4-31B` (pretrained, ungated) | best zero-shot bits/char of 10 models |
| Data | 18.66M tokens of whole poems | ghazals, nazms, web-mined verse, Iqbal, couplets |
| LoRA | r=64, alpha=64 (scale 1), all 7 linear types, no dropout | a style change, not new knowledge; standard SFT rank |
| Embeddings | frozen | the tokenizer already covers Urdu |
| LR | 1e-4, cosine, 3% warmup | standard LoRA SFT range; the step-0 eval shows the zero-shot baseline |
| Batch | 4 x 8 accumulation x 2,048 = 65K tokens/step | ~291 steps/epoch, 582 in all |
| Epochs | 2, eval + checkpoint every 50 steps, keep the best | best checkpoint by poetry eval loss |
| Optimizer | AdamW 8-bit, no weight decay | small optimizer state |
| Packing | BFD + per-poem attention (`padding_free`) | section 2.3 |

Why only 2 epochs? A model that sees Rekhta 3-4 times starts reciting it. The
eval loss curve and the playground's "copied" badge measure that directly, and
the best-checkpoint rule stops at the eval-loss minimum.

What to watch in `outputs/sft/run_summary.json` and the checkpoints'
`trainer_state.json`:
* `eval_poetry_loss` at step 0 is the zero-shot base model; it should fall
  steadily for the first epoch and flatten in the second.
* A train loss falling well below eval loss in epoch 2 means memorization; the
  best checkpoint is then an earlier one.

### 4.1 Result of the first full run (Dec 24, 2026)

Run on one H100, 574 steps (2 epochs, 37.6M tokens seen), 4.5 h of training at
~2,300 tokens/s. Modal preempted the container once at step ~130; it resumed
from checkpoint 100 (the train step now does this automatically).

| Step | 0 | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 | 450 | 500 | 550 | 574 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eval loss (nats/token) | 2.802 | 2.513 | 2.449 | 2.405 | 2.375 | 2.353 | 2.337 | 2.324 | 2.312 | 2.306 | 2.302 | 2.300 | 2.300 |
| Train loss (mean of previous 50 steps) | | 2.640 | 2.480 | 2.419 | 2.393 | 2.361 | 2.331 | 2.261 | 2.256 | 2.252 | 2.241 | 2.236 | |

Reading it:
* Eval loss fell 18% (perplexity 16.5 to 10.0 per token). Most of the gain is
  in the first 100 steps: the model learns the *format* (one misra per line, no
  poet names, no prose) quickly, then slowly gets better at the content.
* In epoch 2 (from step ~290) train loss drops ~0.07 below eval loss while eval
  loss barely moves (2.337 to 2.300). That is the start of memorization; a third
  epoch would not help. Best checkpoint: 550 (2.2999), identical to the final one.
* Roughly converted with the step-0 baseline of 1.42 bits/char, the tuned model
  is at about 1.17 bits/char on the held-out poems.
* Adapter: `outputs/sft/adapter` on the Modal volume (the playground loads it by
  default). Summary: `outputs/sft/run_summary.json`.

* Playground check on 12 held-out prompts (3 empty, 9 misras), 2 samples each,
  200 new tokens, temperature 0.8, fine-tuned vs base on the same seeds:

  | | Fine-tuned | Base |
  | --- | ---: | ---: |
  | Samples that form a ghazal (radif found) | 18 / 24 | 10 / 24 |
  | Rhyme lines keeping the radif | 96% (121/126) | 43% (28/65) |
  | Rhyme lines keeping the qafiya (spelling heuristic) | 62% (78/126) | 17% (11/65) |
  | Lines copied verbatim from the training set | 0 / 302 | 0 / 287 |
  | Lines with bracketed poet names etc. | 0 | 54 |

  The best samples are full, original ghazals that hold radif and qafiya for
  six shers (e.g. from the misra "ہماری آنکھ میں ٹھہرا ہوا سمندر تھا"). Weak
  spots seen: some samples drift into repeating one line pattern, and meter
  (bahr) is not checked by anything yet. That needs a human read or the blind A/B.

## 5. Running on Modal

All state lives on the Modal volume `allama-bot`: data under
`/work/data/dist/poetry_final/`, prepared datasets, checkpoints and adapters
under `/work/outputs/`, and the Hugging Face cache (base weights) under `/hf/`.
`cloud/app.py` runs every step with the repo's relative paths resolving onto the
volume. The image is built once from `cloud/Dockerfile` (Unsloth 2026.12.15,
transformers 5.18.0, TRL 1.20.0, PEFT 0.22.0).

```bash
pip install modal && modal setup
# once: put the poetry data on the volume
modal volume put allama-bot datasets-2026-12-23/poetry_final /work/data/dist/poetry_final

modal run --detach cloud/app.py --step prepare --config configs/smoke_sft.yaml
modal run --detach cloud/app.py --step train   --config configs/smoke_sft.yaml
modal run --detach cloud/app.py --step prepare --config configs/sft_poetry.yaml
modal run --detach cloud/app.py --step train   --config configs/sft_poetry.yaml
# train always resumes from the newest checkpoint in output_dir if one exists, so a rerun after an
# interruption (or Modal restarting a preempted GPU container) continues where it stopped.
# Add --fresh to ignore old checkpoints (or delete output_dir first).
modal run cloud/app.py --step shell --cmd "cat outputs/sft/run_summary.json"
modal deploy cloud/app.py        # playground web page, see section 7
```

Each `--detach` step returns immediately and keeps running in the cloud; follow
it with `modal app logs <app id>`. Training uses one H100 80GB.

Gotchas found on the way (all handled in `cloud/app.py`):
* Unsloth's per-block `torch.compile` recompiles endlessly on Gemma 4 with
  packed variable-length batches (GPU busy, no step ever finishes). Training
  runs with `UNSLOTH_BLOCK_COMPILE=0`.
* `datasets` writes many small cache files; on the Modal volume that is very
  slow, so the cache is on local disk (`HF_DATASETS_CACHE=/tmp/...`).
* `transformers` may try to fetch optimized kernels from the Hub at load time;
  `USE_HUB_KERNELS=NO` turns that off.

## 6. Evaluation

### 6.1 Fixed prompts (`eval/prompts.jsonl`, 28 prompts)

Built by `eval/build_prompts.py` from the **held-out** poems, so no model can
win by reciting the next line from memory. (Famous openings like Ghalib's
"دل ناداں تجھے ہوا کیا ہے" are in the training data and would test recall, not
writing.)

| Mode | Count | Prompt | Tests |
| --- | ---: | --- | --- |
| free_gen | 6 | empty (BOS only) | writing a whole poem |
| misra | 12 | a ghazal's first misra | finishing the sher, then going on |
| sher | 6 | a ghazal's matla (2 misras) | keeping the radif and qafiya the matla sets |
| nazm | 4 | a nazm's first 2 lines | continuing free verse or nazm |

All prompts are from different poets, Rekhta sources only. The rest of each
poem is stored as `reference` for analysis and never shown to raters.

### 6.2 Generation (`eval/generate.py`)

Every model gets identical settings: temperature 0.8, top-p 0.95, up to 320 new
tokens, 3 samples per prompt, fixed seeds. Raters see at most 12 lines.

Models compared:

| Label | What | Role |
| --- | --- | --- |
| `base` | Gemma 4 31B, raw prompt | the untouched starting point |
| `base_fewshot` | Gemma 4 31B with 2 train ghazals before the prompt (`eval/fewshot.txt`) | **the honest baseline**: shows the base model what we want |
| `allama` | Gemma 4 31B + the poetry adapter | the candidate |

Against raw `base`, the empty-prompt items are an easy win, because the base
model wanders into web text (poet names in brackets, commentary, prose).
Beating `base_fewshot` is the result that means something.

On Modal: `modal run --detach cloud/app.py --step generate --args "--model
google/gemma-4-31B --adapter outputs/sft/adapter --load-in-4bit --label allama
--out eval/runs/allama.jsonl"` (and the same for `--step ppl`).

### 6.3 Automated checks (`eval/auto_metrics.py`, informational)

| Metric | Meaning | Target |
| --- | --- | --- |
| urdu_ratio | share of Arabic-script letters | >= 0.95 |
| degenerate | share of samples where > 25% of lines repeat | < 5% |
| distinct2 | unique word bigrams / all bigrams | higher = less repetitive |
| eos_rate | model ended the poem by itself | high for the fine-tuned model |
| copy_rate | share of generated misras found verbatim in the train set | low; high means recitation |

`eval/perplexity.py` adds held-out loss on the 2,331 eval poems, as perplexity
and **bits per character**. Bits per character doesn't depend on the
tokenizer, so it can rank Qalb or Alif on the same poems.

### 6.4 Blind A/B (`eval/make_ab.py` + `eval/score_ab.py`)

```
allama.jsonl ─┐                    ┌─► sheet.html ──► raters ──► answers-*.json ─┐
              ├─► make_ab.py ──────┤                                             ├─► score_ab.py ─► PASS/FAIL
base_fs.jsonl ┘  (random sides,    └─► key.json (kept private) ─────────────────┘
                  shuffled order)
```

* `sheet.html` is one self-contained file: send it to raters by email or chat.
  It shows the opening lines and two poems as "Poem 1" and "Poem 2", in
  Nastaliq. Raters pick Poem 1 / About the same / Poem 2. Answers autosave in
  the browser, and a button downloads them as JSON.
* Model names never appear in the sheet. Sides are randomized per pair and
  pair order is shuffled.
* Default sheet: 28 prompts x 2 samples = 56 pairs, about 20-25 minutes per
  rater. Aim for 3+ native-speaker raters.

`score_ab.py` reports:
* **Headline: win rate over all votes, ties counted as half. Pass = 60% or more.**
* Decisive-vote win rate with a Wilson 95% interval and an exact sign test.
* Pair-level majority, plus splits by prompt mode and by rater.
* Fleiss' kappa for rater agreement (low kappa means a noisy result).

Rough power check: with 3 raters x 56 pairs = 168 votes, a true 60% preference
gives a 95% interval of about ±7.5 points. That's enough to tell 60% from 50%,
not 60% from 65%.

## 7. The poem playground (`eval/playground.py`)

A one-page web app for looking at what the model writes and judging whether it
is valid poetry. `modal deploy cloud/app.py` prints its URL. The URL is public,
so every request needs `?key=<access key>`; the key lives in the Modal secret
`allama-playground` (`modal secret create allama-playground
ALLAMA_PLAYGROUND_KEY=<random string>`). The L40S container starts on the first
request (~35 s: it loads the pre-quantized NF4 base plus the adapter) and shuts
down after 10 idle minutes. A request for 3 samples of ~200 tokens takes 15-30 s.
Add `&config=configs/smoke_sft.yaml` to try another run's adapter. Locally on a
GPU box: `python eval/playground.py --key <key>`.

The deployed page serves `configs/sft_poetry.yaml`: the base model alone until
`outputs/sft/adapter` exists, then base + adapter (a container started before
the adapter was written keeps serving the base until it idles out).

```
┌──────────────────────────────────────────────────────────────────┐
│  [ دل ناداں تجھے ہوا کیا ہے                          ]  ← prompt (RTL) │
│  Samples 3  Temperature 0.8  Top-p 0.95  ☑ Compare with base  [Generate] │
├───────────────────────────────┬──────────────────────────────────┤
│ Fine-tuned                    │ Base model (adapter off)          │
│ #1 ended by itself · radif:   │ #1 hit length limit · radif: —    │
│    کیا ہے · qafiya: ا          │                                  │
│   دل ناداں تجھے ہو[ا] [کیا ہے] ✓ │   دل ناداں تجھے ہوا کیا ہے          │
│   آخر اس درد کی دو[ا] [کیا ہے] ✓ copied │ (میر تقی میر) ...         │
│   ...                         │                                  │
└───────────────────────────────┴──────────────────────────────────┘
```

For every generated poem it shows:

* **Radif** (blue): the word(s) repeated at the end of both lines of the opening
  couplet and of every later couplet's second line. **Qafiya** (orange): the
  rhyming letters just before the radif. Each rhyme line gets ✓ if it keeps both,
  ✗ if it breaks one. This is spelling-based (`eval/textutil.py:ghazal_structure`),
  so rhymes that sound alike but are spelled differently (صحرا / اللہ) show ✗.
  Nazms have no radif, so expect "—" there.
* **copied**: the line appears verbatim in the training set. A good model
  writes new lines; famous prompts invite recitation.
* Whether the model **ended the poem itself** (emitted `<eos>`) or hit the
  length limit, the share of Urdu script, and line counts.

"Compare with base" runs the same prompt and seed with the adapter switched off
(`model.disable_adapter()`), so the fine-tune's effect is visible side by side.
The JSON API is `POST /generate` with `{"prompt", "n", "temperature", "top_p",
"max_new_tokens", "compare_base", "seed"}`.

## 8. Cost

Modal prices (Dec 2026): H100 $3.95/h, A100 80GB $2.50/h, L40S $1.95/h, CPU
negligible. Throughput measured in the smoke test: **~2,000 tokens/s** for
Gemma 4 31B QLoRA on one H100 (32.6 s per 65K-token step).

| Step | Tokens | GPU hours | Cost |
| --- | ---: | ---: | ---: |
| Base-model bake-off (10 models, A100s) | 10 x 0.4M | ~2 | ~$6 |
| Smoke tests (H100, incl. first weight download) | 0.3M x 2 | ~0.7 | ~$3 |
| Fine-tune, 2 epochs (H100), actual | 37.6M | 4.5 train + ~0.5 eval + ~0.3 lost to preemption | ~$21 |
| Playground (L40S, only while in use) | | ~1 | ~$2 |
| Eval generations + perplexity (H100) | small | ~1 | ~$4 |
| **Total so far + one full pass** | | | **~$37** |

Well inside the ~$100 budget. Cost levers: 1 epoch halves the fine-tune; Gemma
4 26B-A4B (4B active parameters, 1.48 bits/char zero-shot) would train several
times faster if MoE QLoRA proves stable.

## 9. Known risks

| Risk | Mitigation |
| --- | --- |
| Recitation instead of writing (big models memorize Rekhta) | held-out prompts, copy badge in the playground, copy_rate metric, 2 epochs max, best checkpoint by eval loss |
| Web-mined verse (1.9M tokens, ~93% clean) teaches noise | drop it from `poetry_final` and rerun (~$20) |
| Packing cross-contamination | per-poem attention (`padding_free`), chunks never cross poem boundaries |
| Run dies mid-way | checkpoints every 50 steps on the volume; Modal retries preempted containers and the train step resumes from the newest checkpoint automatically (first run, Dec 24, was preempted at step ~130) |
| Unsloth version drift / compile bugs | versions pinned (`cloud/Dockerfile`, `requirements-train.txt`); block compile off; `backend: hf` fallback in the config |
| Gemma 4 grammar slips in Urdu (gender agreement, oblique case) | check in the playground; CPT on the prepared 300M-token corpus is the fallback |
