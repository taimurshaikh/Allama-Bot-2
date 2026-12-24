# Architecture

End-to-end pipeline for Allama-Bot. Phase 1 (foundation model) is the current
focus; Phase 2 (instruction-tuned chat) comes after eval passes.
See [phase1.md](phase1.md) for training format, eval, and deliverables.

## Data pipeline

```
Data Sources
↓
Raw Corpus (`data/raw/ur/`, `data/raw/poetry/`)
↓
Cleaning Pipeline (`data/cleaning/`)
  Stage A clean  (normalize + filter)  → `data/clean/`
  Stage B dedup  (exact + MinHash LSH) → `data/dedup/`
  Stage C blend  (token-budget sample) → `data/processed/`
↓
Packaging (`data/package_dataset.py` → `data/dist/`)
```

## Training pipeline (Phase 1)

```
Base-model bake-off (eval/base_compare/: fertility + zero-shot bits/char, 10 models)
↓
Gemma 4 31B, pretrained base
↓
data/dist/poetry_final/  (18.7M Gemma tokens of whole poems)
↓
Poetry SFT (QLoRA on Modal, free-form/unconditional, no poet or form prefix)
↓
Allama-Bot Poetry Base v1  (adapter; merge optional)
↓
Poem playground (eval/playground.py) + blind eval → publish to Hugging Face
```

The general Urdu corpus (`data/dist/general/`, ~300M tokens) was built for a
continued-pretraining stage that is now deferred ([base_model.md](base_model.md)).

## Training pipeline (Phase 2, later)

```
Allama-Bot Poetry Base v1
↓
Instruction SFT (chat-format pairs)
↓
Allama-Bot Chat
↓
vLLM + web app
```

## Directory layout

- `data/files/` — manual archives
- `data/downloaders/`, `data/extractors/` — populate `data/raw/`
- `data/cleaning/` — config-driven cleaning stages + `pipeline.yaml`
- `data/clean/<split>/<source>.jsonl.gz` + `clean_report.{json,md}`
- `data/dedup/<split>/<source>.jsonl.gz` + `dedup_report.{json,md}`
- `data/processed/<split>/<source>.jsonl.gz` + `blend_report.{json,md}`
- `data/dist/<split>/shards/*.jsonl.gz` + `manifest.json`
- `data/dist/stats.{json,md}` — token inventory
- `configs/` — training configs (`sft_poetry.yaml`, `smoke_sft.yaml`)
- `training/` — data prep, QLoRA training, adapter merge
- `cloud/app.py` — Modal app for every GPU step and the playground
- `eval/` — fixed eval prompts, generation, metrics, blind A/B, playground, base-model bake-off

See [cleaning.md](cleaning.md) for the cleaning pipeline and [status.md](status.md)
for the current handoff.
