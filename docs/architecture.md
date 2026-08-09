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
data/dist/general/  (~300M tokens)
↓
Urdu CPT (QLoRA on Llama 3.1 8B)
↓
Allama-Bot Urdu Base
↓
data/dist/poetry/  (5–20M tokens, expand first)
↓
Poetry SFT (QLoRA, free-form/unconditional, no poet or form prefix)
↓
Allama-Bot Poetry Base v1
↓
Blind eval → publish to Hugging Face
↓
Completion demo (Gradio Space or Inference Endpoint)
```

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
- `configs/` — training configs (reserved)
- `eval/` — fixed eval prompts (reserved)

See [cleaning.md](cleaning.md) for the cleaning pipeline and [status.md](status.md)
for the current handoff.
