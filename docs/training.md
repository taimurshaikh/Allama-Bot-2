# Training and evaluation (Phase 1)

This is the guide to everything between "datasets built" and "model passes the
blind test": how the data is formatted, what each training stage does and why
its settings are what they are, how the eval works, and what a run costs.

Code: `training/` (data prep, training, merge), `configs/` (one YAML per run),
`eval/` (prompts, generation, metrics, A/B), `scripts/run_gpu_pipeline.sh`
(the runbook). Status as of 2026-12-23: everything is written and tested on CPU
with a tiny model. No GPU run has happened yet.

## 1. The big picture

```
                 ┌──────────────────────────────┐
                 │ Llama 3.1 8B base (English-  │
                 │ heavy, weak Urdu)            │
                 └──────────────┬───────────────┘
                                │  Stage 1: CPT, 298.5M tokens, 1 epoch
                                │  QLoRA r=128 + full embed/lm_head
                                ▼
                 ┌──────────────────────────────┐
                 │ Allama-Bot Urdu Base         │  outputs/cpt-merged
                 │ (fluent Urdu prose + verse)  │
                 └──────────────┬───────────────┘
                                │  Stage 2: poetry SFT, 37.25M tokens, 2 epochs
                                │  QLoRA r=64, fresh adapter
                                ▼
                 ┌──────────────────────────────┐
                 │ Allama-Bot Poetry Base v1    │  outputs/sft-merged
                 │ (completion model)           │
                 └──────────────┬───────────────┘
                                │  eval: perplexity, auto metrics,
                                ▼  blind A/B vs base Llama (bar: 60%)
```

Both stages use the **same objective**: predict the next token, loss on every
token. There is no chat template and no prompt masking anywhere. "SFT" here
just means "a second, smaller round of language modeling on poems only". What
makes stage 2 different is the data, a fresh adapter, and a higher learning
rate.

Why two stages instead of one? Stage 1 teaches the model Urdu itself:
vocabulary, grammar, idiom, register, from 300M tokens of prose. Stage 2 then
only has to teach the *shape* of poetry (misras, radif, qafiya, meter, the
maqta with the takhallus). Poetry alone (37M tokens) is too little to also
teach the language. Qalb and Alif used the same split.

## 2. Data format

### 2.1 One document = one training example

Every document (a poem, a Wikipedia article, a news story) becomes:

```
<|begin_of_text|> غم جب ان کا دیا ہوا غم ہے \n حیف اس آنکھ پر جو پر نم ہے \n ... <|end_of_text|>
      BOS                     misra 1                     misra 2                     EOS
```

This one choice gives the two inference modes from `docs/phase1.md` for free:

| You give the model | It has learned that this means | So it |
| --- | --- | --- |
| `BOS` only (empty prompt) | a new document starts here | writes a poem from its opening (matla) |
| `BOS` + 1-2 misras + `\n` | a poem is underway | continues it, keeping radif/qafiya |
| (during generation) | `EOS` = the poem is finished | stops by itself after the maqta |

### 2.2 Long documents are split at line breaks

The context window is 2,048 tokens. 99% of poems are shorter (median 297
tokens, p99 972), but 121 long nazms and many prose articles are not. They are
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
tested in `tests/training/test_data.py`.)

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

`python -m training.prepare_data --config <cfg>` tokenizes once on CPU and saves
HF datasets to `data/prepared/<stage>/`. Measured on the real data (Dec 23):

| Set | Chunks | Tokens | Steps/epoch |
| --- | ---: | ---: | ---: |
| CPT train | 338,910 | 298,481,427 | ~2,324 (131K tokens/step) |
| CPT held-out (0.3% of docs) | 1,009 | 907,919 | eval only |
| Poetry train | 117,790 | 37,254,303 | ~581 (65K tokens/step) |
| Poetry eval | 2,339 | 757,008 | eval only |

The poetry eval set is also attached to stage 1, so we can watch poetry loss
fall during CPT even though CPT never trains on poems from the eval split.

### 2.5 A tokenizer fact that shapes everything

Llama 3's tokenizer is poor at Urdu. Common letters like ہ ے ں ھ are split into
two byte-level tokens each:

| Text | Words | Tokens |
| --- | ---: | ---: |
| دل ناداں تجھے ہوا کیا ہے | 6 | 21 |
| The heart is foolish, what has happened to you | 9 | 10 |

Across the poetry set it is **3.1 tokens per Urdu word** (about 24 per misra),
versus about 1.1 for English. Two consequences:

1. Everything costs ~3x more than the word count suggests (37M tokens of
   poetry is "only" 12M words).
2. The embedding rows and output-head rows for those byte tokens were barely
   trained on Urdu. That is why stage 1 trains `embed_tokens` and `lm_head` in
   full (next section). Qalb and Alif did the same.

Extending the vocabulary with Urdu tokens would fix the cost, but it needs far
more CPT data to train new embeddings from scratch. Not worth it at this budget.

## 3. QLoRA in one page

An 8B model in bf16 is 16 GB of weights, and full fine-tuning needs ~4x that
again for gradients and optimizer state. QLoRA avoids almost all of it:

```
                 frozen, 4-bit NF4 (~5.5 GB)        trainable, bf16
 x ──► [ W (4096 x 4096) ] ───────────────┐
  │                                        (+) ──► y
  └──► [ A (4096 x r) ] ─► [ B (r x 4096) ] ┘ × scale
```

* The base weights `W` are quantized to 4 bits and never change.
* Each linear layer gets a low-rank side path `B·A` with rank `r`. Only `A` and
  `B` train. With r=128 on all 7 linear layer types of all 32 blocks, that's
  ~336M parameters (4% of the model). Stage 1 also trains the embedding and
  output matrices in full (2 x 525M), so ~1.4B parameters train there.
* `scale` is `alpha / r` for plain LoRA, or `alpha / sqrt(r)` for rsLoRA.
  rsLoRA keeps updates from shrinking as rank grows, which matters at r=128.
* After training, `B·A·scale` is added into a 16-bit copy of `W`
  (`training/merge.py`), giving an ordinary model with no adapter.

`training/merge.py` always merges into the **original bf16** weights, not the
4-bit copy the adapter trained against, so the merged model keeps full
precision. The CPU test checks that the merged model's logits match
base + adapter.

## 4. Stage 1: continued pretraining (CPT)

Config: `configs/cpt_llama31_8b.yaml`.

| Setting | Value | Why |
| --- | --- | --- |
| Base | `unsloth/Meta-Llama-3.1-8B` | ungated mirror of Meta's base model, same weights and tokenizer |
| Data | 298.5M tokens, 1 epoch | FineWeb-2 169M, Urdu Wikipedia 82M, Makhzan 18M, English Wikipedia 30M (10% replay against forgetting) |
| LoRA | r=128, alpha=32, rsLoRA, all 7 linear types | high rank because CPT adds a lot of new knowledge; this is the Qalb/Alif rank |
| Embeddings | `embed_tokens` + `lm_head` trained in full | Urdu byte tokens are undertrained (section 2.5) |
| LR | 5e-5 for LoRA, 5e-6 for embeddings, cosine, 2% warmup | Unsloth's CPT guidance (embedding LR 2-10x lower). Full-matrix updates need a smaller step than low-rank ones. |
| Batch | 8 x 8 accumulation x 2,048 = 131K tokens/step | ~2,300 steps: enough for the cosine schedule, big enough for stable gradients |
| Optimizer | AdamW 8-bit, no weight decay | 8-bit states save ~6 GB on the 1B embedding/head params |
| Eval | every 250 steps + at step 0 | step 0 records base Llama's loss as the baseline |
| Checkpoints | every 250 steps, keep 3 | a dead machine loses at most ~3 h; `--resume` picks up |

How these differ from Qalb/Alif (r=128, alpha=32, LR 2e-5, embed LR 2e-6):
same rank and alpha, but with rsLoRA and LR 5e-5. Without rsLoRA, alpha=32 at
r=128 scales the adapter by 0.25, which with LR 2e-5 makes for very small
updates. The step-0 eval and the held-out loss curve will show if 5e-5 is too
hot. If held-out loss spikes or English loss climbs, drop to 2e-5.

What to watch in the log:
* `eval_heldout_loss`: should drop fast in the first few hundred steps, then
  flatten.
* `eval_poetry_loss`: should drop too, though no poem from the eval split is in
  the CPT data.
* `train loss`: should track held-out loss. A widening gap would mean
  memorization, unlikely in 1 epoch.

## 5. Stage 2: poetry fine-tuning

Config: `configs/sft_poetry.yaml`.

| Setting | Value | Why |
| --- | --- | --- |
| Start from | `outputs/cpt-merged` (quantized to 4-bit on load) | stage 1's model, with the CPT adapter merged in |
| Data | 37.25M tokens of whole poems | ghazals 27.4M, nazms 6.0M, web-mined verse 3.6M, Iqbal + couplets 0.2M |
| LoRA | fresh adapter, r=64, alpha=64 (scale 1), all linear | a style change, not new knowledge, so lower rank. Embeddings stay frozen. |
| LR | 1e-4 cosine, 3% warmup | standard LoRA SFT range |
| Epochs | 2, eval every 100 steps, keep the best | best checkpoint picked by poetry eval loss |
| Batch | 8 x 4 x 2,048 = 65K tokens/step | ~580 steps/epoch |

Why a fresh adapter on a merged model instead of continuing the CPT adapter?
It leaves a clean "Urdu Base" checkpoint to evaluate and publish on its own,
and lets the eval separate what CPT did from what SFT did.

Why only 2 epochs? Poetry is the data we most care about, but a model that
sees Rekhta 3-4 times starts reciting it. The eval measures that directly
(copy rate, section 6.3), and the best-checkpoint rule stops at the eval-loss
minimum.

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
| `base` | Llama 3.1 8B, raw prompt | the baseline named in `docs/phase1.md` |
| `base_fewshot` | Llama 3.1 8B with 2 train ghazals before the prompt (`eval/fewshot.txt`) | **the honest baseline**: shows the base model what we want |
| `cpt` | Urdu Base | what CPT alone buys |
| `allama` | Poetry Base v1 | the candidate |

Against raw `base`, the empty-prompt items are an easy win, because the base
model writes English. Beating `base_fewshot` is the result that means
something.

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

## 7. Running it

```bash
# On the GPU box (Ubuntu + CUDA, e.g. a RunPod PyTorch template), in tmux:
git clone https://github.com/taimurshaikh/Allama-Bot-2 && cd Allama-Bot-2
export HF_TOKEN=...  HF_DATA_REPO=<you>/allama-data   # private dataset with cpt_general/ + poetry_final/
bash scripts/run_gpu_pipeline.sh setup   # deps, data, tokenize both stages
bash scripts/run_gpu_pipeline.sh smoke   # 30 steps each; prints tokens/sec and GPU memory
bash scripts/run_gpu_pipeline.sh cpt     # long run; rerun the same command to resume
bash scripts/run_gpu_pipeline.sh sft
bash scripts/run_gpu_pipeline.sh eval
```

Getting the data there: the built files are in the project folder
`datasets-2026-12-23/` (~250 MB compressed). The easiest route is uploading it
once to a private HF dataset (`hf upload <you>/allama-data datasets-2026-12-23
--repo-type dataset`) and letting `setup` download it.

Before the long run, check the smoke output:
* No out-of-memory error. If there is one, use
  `train.per_device_train_batch_size=4 train.gradient_accumulation_steps=16`
  (same tokens per step).
* `approx_tokens_per_second`: multiply out the CPT hours (298.5M / tok/s / 3600)
  before paying for the full run.
* If Unsloth fails on `padding_free`, add `train.padding_free=false` (it still
  packs, with attention isolated through position ids).
* `backend=hf` runs the same thing on plain transformers + PEFT, slower but
  independent of Unsloth.

Then copy `outputs/cpt/adapter`, `outputs/sft/adapter`, `outputs/*/run_summary.json`
and `eval/runs/` off the box (the merged models are 16 GB each and can be
rebuilt from the adapters with `training/merge.py`).

## 8. Cost estimate

Prices: RunPod on-demand secure cloud, Dec 2026: A100 80GB PCIe $2.09/h, A100
SXM $2.19/h, H100 PCIe $2.89/h, H100 SXM $4.39/h. Community cloud is usually
cheaper. Throughput is an estimate, about 3,000 tokens/s for 8B QLoRA with
Unsloth on an A100 (somewhat lower in stage 1 because embed/lm_head train in
full). The smoke test replaces this guess with a measurement.

| Step | Tokens | A100 80GB hours | Cost at $2.09/h |
| --- | ---: | ---: | ---: |
| Setup + smoke tests | small | ~0.5 | ~$1 |
| Stage 1 CPT | 298.5M | ~26-30 | ~$55-63 |
| Merge + stage 2 SFT (2 epochs) | 74.5M | ~6-7 | ~$13-15 |
| Merges + eval generations | small | ~1 | ~$2 |
| **One clean pass** | | **~34-38** | **~$71-81** |

With a 30% buffer for a failed or repeated run, budget about **$100**, half the
$200 project cap. An H100 PCIe should finish in roughly 60% of the time for
about the same money.

Cost levers if needed: CPT on 150M tokens halves stage 1 (~$30). SFT for 1
epoch saves ~$6.

## 9. Known risks

| Risk | Mitigation |
| --- | --- |
| LR 5e-5 too high for CPT (loss spikes, English degrades) | step-0 baseline + held-out curve; the 10% English replay; fall back to 2e-5 |
| Recitation instead of writing | held-out prompts, copy_rate metric, 2 epochs max, best-checkpoint by eval loss |
| Web-mined verse (3.6M tokens, ~93% clean) teaches noise | can be dropped from `poetry_final` (33.6M left) and SFT rerun for ~$12 |
| Packing cross-contamination | per-document attention (`padding_free`), chunks never cross poem boundaries |
| Machine dies mid-CPT | checkpoints every 250 steps, `--resume`; copy `outputs/cpt` off-box periodically |
| Unsloth version drift | versions pinned in `requirements-train.txt`; `backend: hf` fallback |
