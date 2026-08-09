---
description: 
alwaysApply: true
---

# Allama-Bot

Allama-Bot is a research project building an open-source Urdu poetry foundation
model.

## Phase 1 (current): Poetry Base

Ship **Allama-Bot Poetry Base v1** — Llama 3.1 8B adapted for Urdu poetry
generation, published as a **completion model** on Hugging Face. Users supply a
text prefix; the model generates a continuation. Not a chatbot.

Primary objectives:

1. Learn the end-to-end LLM lifecycle.
2. Build a high-quality Urdu corpus.
3. Continue-pretrain Llama 3.1 8B on Urdu (~300M tokens).
4. Fine-tune for poetry generation (5–20M tokens).
5. Publish weights + completion demo; pass blind human eval.

Full spec: `docs/phase1.md`

## Phase 2 (later): Chat assistant

Instruction-tune Phase 1 weights for natural-language control ("generate a ghazal
about X in the style of Y") and deploy as a chat web app.

## Non-goals

- Competing with frontier models.
- Building a general purpose multilingual assistant.
- Training from scratch.

When making decisions:

- Prioritize simplicity.
- Prioritize data quality over dataset size.
- Prioritize reproducibility.
- Prefer cheap solutions.
- Target total budget below $200.

Current stage:
DATA PIPELINE. Corpus collected and packaged (`data/dist/`); cleaning /
down-sampling pipeline implemented (`data/cleaning/`). Next: run the cleaning
pipeline at full scale, expand poetry data, then training-prep.

Handoff details: `docs/status.md`
