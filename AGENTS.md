---
description: 
alwaysApply: true
---

# Allama-Bot

Allama-Bot is a research project whose goal is to build a language model with strong Urdu language capabilities and exceptional Urdu poetry generation.

Primary objectives:

1. Learn the end-to-end LLM lifecycle.
2. Build a high-quality Urdu corpus.
3. Continue pretrain Llama 3.1 8B on Urdu.
4. Fine tune for poetry generation.
5. Deploy as a public web application.

Non-goals:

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
pipeline at full scale, then training-prep.

Handoff details: `docs/status.md`
