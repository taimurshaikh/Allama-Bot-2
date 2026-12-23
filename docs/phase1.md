# Phase 1: Allama-Bot Poetry Base

Phase 1 ships a **foundation Urdu poetry model** — not a chatbot. The goal is to
prove generation quality on a <$200 budget, publish reproducible weights, and
leave instruction tuning and a chat UI for Phase 2.

See also: [vision.md](vision.md) (long-term goals), [architecture.md](architecture.md)
(end-to-end pipeline), [status.md](status.md) (current handoff).

## Product definition

**Allama-Bot Poetry Base v1** — Llama 3.1 8B that has been:

1. Continued-pretrained (QLoRA) on a curated ~300M-token Urdu subset.
2. Fine-tuned (QLoRA) on an expanded Urdu poetry corpus.

**Inference mode:** text completion. The user supplies a prompt prefix; the model
generates a continuation. No chat template, no system/user/assistant roles.

**Not in Phase 1:**

- Natural-language instructions ("write a ghazal about rain in Faiz's style").
- Poetry explanation, Q&A, or general assistant behavior.
- A production chat web app.

Those require **Phase 2 instruction tuning** on top of the Phase 1 weights.

## Training stages

```
Llama 3.1 8B (base)
    │
    ▼  Stage 1: Urdu CPT (QLoRA)
    │  Data: data/dist/general/  (~300M tokens after cleaning/blend)
    │  Objective: causal LM on plain Urdu text
    │
Allama-Bot Urdu Base
    │
    ▼  Stage 2: Poetry SFT (QLoRA)
    │  Data: data/dist/poetry/  (target 5–20M tokens; expand first)
    │  Objective: causal LM on formatted poetry records
    │
Allama-Bot Poetry Base v1   ← Phase 1 deliverable
    │
    ▼  Phase 2 (later): Instruction SFT + chat UI
Allama-Bot Chat
```

### Stage 1: Urdu continued pretraining

| Item | Target |
| --- | --- |
| Base model | `meta-llama/Llama-3.1-8B` |
| Method | QLoRA (4-bit base, rank 64–128) |
| Data | Cleaned/blended general split (~270M Urdu + ~30M English replay) |
| Format | Raw `text` field, one document per training example |
| Budget | ~$30–50 (1 epoch, single A100/L4-class GPU) |

Purpose: improve Urdu fluency and literary register without catastrophic
forgetting of English (10% English replay per `docs/dataset.md`).

### Stage 2: Poetry fine-tuning

| Item | Target |
| --- | --- |
| Starting weights | Stage 1 checkpoint |
| Method | QLoRA (same adapter stack or fresh LoRA on top) |
| Data | Poetry split, expanded to 5–20M tokens |
| Format | Raw poem text, no metadata prefix (see below) |
| Budget | ~$5–15 (poetry corpus is small; multiple epochs feasible) |

Purpose: specialize the Urdu-adapted base for ghazal/nazm generation and sher
continuation.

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
2. For each prompt, generate continuations from **base Llama 3.1 8B** and
   **Allama-Bot Poetry Base v1** (same temperature, top-p, max tokens).
3. Present pairs to 3+ native Urdu speakers (order randomized, model identity hidden).
4. Ask: "Which continuation is better Urdu poetry?"

**Pass criteria:** Allama-Bot preferred on ≥60% of pairs.

### Secondary checks (automated, informational)

- **Urdu script ratio** in outputs ≥95% (no English collapse).
- **Repetition rate** — no degenerate loops in >5% of samples.
- **Length sanity** — ghazal continuations typically 100–800 tokens.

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
| **Completion demo** | HF Space (Gradio) or Inference Endpoint — text box in, poem out |
| **Data manifests** | `data/dist/*/manifest.json` + cleaning reports for reproducibility |
| **Training config** | LoRA rank, lr, epochs, hardware — in `configs/` when training starts |

The demo is intentionally minimal: a text area, generate button, and output pane.
No chat history, no instruction parsing.

## Data prerequisites

Phase 1 training should not start until:

| Prerequisite | Status (2026-07) | Target |
| --- | --- | --- |
| Cleaning pipeline run at full scale | Done (2026-12-23): 298.9M-token CPT corpus | ~300M-token CPT subset |
| Poetry corpus expanded | Done (2026-12-23): 37.0M train tokens | 5–20M tokens |
| Poetry SFT formatter | Done: `training/prepare_data.py` (BOS + poem + EOS, no prefix) | raw-text training data |
| Eval prompt set | Done: 28 prompts in `eval/prompts.jsonl` + A/B harness | 20–30 fixed prompts in `eval/` |

Training plan, settings and cost: [training.md](training.md).

Poetry expansion is the main blocker for Stage 2. Priority poets: Ghalib, Iqbal,
Faiz, Meer, Parveen Shakir. Reuse `data/poetry/common.py` schema.

## Budget estimate

| Stage | GPU | Est. cost |
| --- | --- | --- |
| Urdu CPT (1 epoch, 300M tokens) | A100 40GB ~12–16 hrs | $30–50 |
| Poetry SFT (3–5 epochs, ≤20M tokens) | L4/A10 ~2–4 hrs | $5–15 |
| Eval + demo hosting | HF free tier | $0 |
| Failed runs / iteration buffer | — | ~$30–50 |
| Phase 2 (later) | — | ~$40–80 |
| **Total project** | | **~$105–195** |

Phase 1 training alone (~$35–65) is well within the $200 budget. The 300M CPT
target doubles the original 150M cap while keeping quality-weighted blend ratios
unchanged; cost scales roughly linearly with tokens (~$0.10–0.17 per million per
epoch). The full 2.66B raw corpus (~$215–270/epoch) remains out of budget.

## Phase 2 preview (out of scope for now)

Phase 2 adds controllability and UX on top of Phase 1 weights:

- Curate instruction dataset: `{"instruction": "...", "output": "..."}` pairs.
- SFT with chat template (Llama 3.1 instruct format).
- Capabilities: "generate about X", "in style of Y", "explain this sher".
- Ship: chat web app (vLLM + frontend).

Phase 2 should not begin until Phase 1 passes the blind preference eval.

## Decisions made at training-prep (2026-12-23)

- LoRA rank, LR, epochs: see `configs/` and [training.md](training.md)
  (CPT r=128 rsLoRA + full embed/lm_head, LR 5e-5 / 5e-6, 1 epoch; SFT r=64,
  LR 1e-4, 2 epochs with best-checkpoint selection).
- Adapters are merged into bf16 weights after each stage (`training/merge.py`);
  the merged SFT model is what gets published.
- Poetry SFT trains on full poems (BOS + poem + EOS). Sher continuation works
  from the same data because every poem is learned from its first misra.
- Still open: HF model license (likely the Llama 3.1 community license).
