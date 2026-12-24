# Phase 1: Allama-Bot Poetry Base

Phase 1 ships a **foundation Urdu poetry model** — not a chatbot. The goal is to
prove generation quality on a <$200 budget, publish reproducible weights, and
leave instruction tuning and a chat UI for Phase 2.

See also: [vision.md](vision.md) (long-term goals), [architecture.md](architecture.md)
(end-to-end pipeline), [status.md](status.md) (current handoff).

## Product definition

**Allama-Bot Poetry Base v1** — Gemma 4 31B (pretrained base) fine-tuned with
QLoRA on a curated Urdu poetry corpus (~18.7M Gemma tokens of whole poems).

The base was chosen on Dec 24, 2026 by measuring 10 open models on our held-out
poems ([base_model.md](base_model.md)). The original plan (Llama 3.1 8B with a
300M-token Urdu continued-pretraining stage first) was dropped: Llama predicts
Urdu poetry far worse (1.96 vs 1.42 bits per character) and spends twice the
tokens per word.

**Inference mode:** text completion. The user supplies a prompt prefix; the model
generates a continuation. No chat template, no system/user/assistant roles.

**Not in Phase 1:**

- Natural-language instructions ("write a ghazal about rain in Faiz's style").
- Poetry explanation, Q&A, or general assistant behavior.
- A production chat web app.

Those require **Phase 2 instruction tuning** on top of the Phase 1 weights.

## Training stages

```
Gemma 4 31B (pretrained base, chosen by bake-off)
    │
    ▼  Poetry fine-tune (QLoRA)
    │  Data: poetry_final/train (18.7M Gemma tokens of whole poems)
    │  Objective: causal LM on raw poem text
    │
Allama-Bot Poetry Base v1   ← Phase 1 deliverable
    │
    ▼  Phase 2 (later): Instruction SFT + chat UI
Allama-Bot Chat
```

### Poetry fine-tuning

| Item | Target |
| --- | --- |
| Starting weights | `google/gemma-4-31B` (pretrained, not instruct) |
| Method | QLoRA (4-bit NF4 base, rank 64, all linear layers) on one H100 (Modal) |
| Data | Poetry split, 18.7M tokens, 2 epochs, best checkpoint by held-out loss |
| Format | Raw poem text, no metadata prefix (see below) |
| Budget | ~$22 (measured ~2,000 tokens/s) |

Urdu continued pretraining is deferred. The 300M-token general corpus is built
and the training code can run it from a config; it comes back only if the
fine-tuned model shows grammar or vocabulary errors.

## Training format (poetry SFT)

Each training example is just the poem text — no poet/form prefix, no
conditioning of any kind. Phase 1 is a **free-form, unconditional** poetry
model, same framing as the v0 char-LSTM baseline (`docs/v0-lstm.md`): the
model learns "what Urdu poetry looks like" as a whole, not "write like poet
X" or "write a ghazal specifically." Style/form steering is deferred to
Phase 2 instruction tuning, where it belongs behind an actual instruction
interface rather than a hand-rolled prefix syntax.

```
{poem text}
```

Example:

```
دل میں ابواب کھولے رکھا ہے
وہ آئے تو سلام کر لیں...
```

Rules:

- Poem text keeps line breaks (one sher per line).
- Diacritics are preserved for poetry (per cleaning config).
- `poet`/`form` fields stay in the raw corpus schema for data provenance and
  analysis (e.g. the radif-learning check we ran on the LSTM), but are
  dropped at training-format time — same as the LSTM dataset loader already
  does today.

### Inference prompt patterns

Phase 1 supports two completion modes, both free-form:

| Mode | Prompt | Expected behavior |
| --- | --- | --- |
| **Free generation** | `""` (empty prompt / BOS only) | Model generates a poem unconditionally |
| **Sher continuation** | `{first 1–2 lines}\n` | Model continues from a user-supplied prefix |

No poet or form conditioning exists in Phase 1. Reliable "in the style of Y
about topic X" needs Phase 2 instruction tuning.

## Evaluation protocol

Phase 1 success is measured by blind human preference, not automated metrics.

### Primary eval: blind preference

1. Sample 20–30 prompts (mix of free-gen, continuation, and form-only).
2. For each prompt, generate continuations from **base Gemma 4 31B** (raw and
   few-shot) and **Allama-Bot Poetry Base v1** (same temperature, top-p, max
   tokens).
3. Present pairs to 3+ native Urdu speakers (order randomized, model identity hidden).
4. Ask: "Which continuation is better Urdu poetry?"

**Pass criteria:** Allama-Bot preferred on ≥60% of pairs.

### Secondary checks (automated, informational)

- **Urdu script ratio** in outputs ≥95% (no English collapse).
- **Repetition rate** — no degenerate loops in >5% of samples.
- **Length sanity** — ghazal continuations typically 50–400 Gemma tokens.
- **Hands-on checks** in the poem playground (`eval/playground.py`): radif and
  qafiya kept, lines copied from training, poem ended by itself.

### Eval prompts (starter set)

Keep a fixed `eval/prompts.jsonl` in the repo (to be created at training-prep):

```json
{"mode": "continuation", "prompt": "دل میں ابواب کھولے رکھا ہے\n"}
{"mode": "free_gen", "prompt": ""}
{"mode": "free_gen", "prompt": ""}
```

## Deliverables

| Deliverable | Description |
| --- | --- |
| **Hugging Face model repo** | `allama-bot-poetry-base-v1` (name TBD) with model card |
| **Model card** | Training data summary, eval results, prompt format, limitations |
| **Completion demo** | Poem playground (`eval/playground.py`, served on Modal) — text box in, poem out; later an HF Space |
| **Data manifests** | `data/dist/*/manifest.json` + cleaning reports for reproducibility |
| **Training config** | LoRA rank, lr, epochs, hardware — in `configs/` when training starts |

The demo is intentionally minimal: a text area, generate button, and output pane.
No chat history, no instruction parsing.

## Data prerequisites

Phase 1 training should not start until:

| Prerequisite | Status (2026-07) | Target |
| --- | --- | --- |
| Cleaning pipeline run at full scale | Done (2026-12-23): 298.9M-token CPT corpus (CPT now deferred) | ~300M-token CPT subset |
| Poetry corpus expanded | Done (2026-12-23): 18.7M Gemma train tokens (37.0M Llama) | 5–20M tokens |
| Base model chosen | Done (2026-12-24): Gemma 4 31B ([base_model.md](base_model.md)) | measured, not assumed |
| Poetry SFT formatter | Done: `training/prepare_data.py` (BOS + poem + EOS, no prefix) | raw-text training data |
| Eval prompt set | Done: 28 prompts in `eval/prompts.jsonl` + A/B harness | 20–30 fixed prompts in `eval/` |

Training plan, settings and cost: [training.md](training.md).

Poetry expansion is the main blocker for Stage 2. Priority poets: Ghalib, Iqbal,
Faiz, Meer, Parveen Shakir. Reuse `data/poetry/common.py` schema.

## Budget estimate

| Stage | GPU | Est. cost |
| --- | --- | --- |
| Base-model bake-off (10 models) | Modal A100s ~2 h | ~$6 (done) |
| Smoke tests | Modal H100 ~0.7 h | ~$3 (done) |
| Poetry fine-tune (2 epochs, 18.7M tokens) | Modal H100 ~5.6 h | ~$22 |
| Eval generations + playground | Modal H100 / L40S | ~$6 |
| Failed runs / iteration buffer | — | ~$30 |
| Phase 2 (later) | — | ~$40–80 |
| **Total project** | | **~$105–150** |

Detailed, measured numbers: [training.md](training.md) §8.

## Phase 2 preview (out of scope for now)

Phase 2 adds controllability and UX on top of Phase 1 weights:

- Curate instruction dataset: `{"instruction": "...", "output": "..."}` pairs.
- SFT with a chat template (Gemma's turn format).
- Capabilities: "generate about X", "in style of Y", "explain this sher".
- Ship: chat web app (vLLM + frontend).

Phase 2 should not begin until Phase 1 passes the blind preference eval.

## Decisions made at training-prep (2026-12-23, revised 2026-12-24)

- Base model: Gemma 4 31B, picked by measurement ([base_model.md](base_model.md)).
  CPT deferred.
- LoRA rank, LR, epochs: see `configs/sft_poetry.yaml` and [training.md](training.md)
  (r=64, alpha=64, LR 1e-4 cosine, 2 epochs with best-checkpoint selection).
- The adapter can be merged into bf16 weights (`training/merge.py`) for
  publishing; the playground and eval load base + adapter directly.
- Poetry SFT trains on full poems (BOS + poem + EOS). Sher continuation works
  from the same data because every poem is learned from its first misra.
- Still open: HF model license (the Gemma terms of use apply to derivatives).
