---
description: 
alwaysApply: true
---

# Allama-Bot

Allama-Bot is a research project building an open-source Urdu poetry foundation
model.

## Phase 1 (current): Poetry Base

Ship **Allama-Bot Poetry Base v1** — Gemma 4 31B (pretrained base) fine-tuned
with QLoRA for Urdu poetry generation, published as a **completion model** on
Hugging Face. Users supply a
text prefix; the model generates a continuation. Not a chatbot.

Primary objectives:

1. Learn the end-to-end LLM lifecycle.
2. Build a high-quality Urdu corpus.
3. Pick the base model by measurement (done Dec 24: Gemma 4 31B, `docs/base_model.md`).
4. Fine-tune for poetry generation (~19M Gemma tokens of whole poems). Urdu
   continued pretraining is deferred: revisit only if the fine-tune shows
   grammar errors.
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
FINE-TUNING. Base model chosen (docs/base_model.md). Training runs on Modal
(`cloud/app.py`, docs/training.md). The poem playground (`eval/playground.py`)
serves the model for hands-on checks. Next: blind A/B eval.

Handoff details: `docs/status.md`
