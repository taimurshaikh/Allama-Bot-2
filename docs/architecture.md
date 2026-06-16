Data Sources
↓
Raw Corpus (`data/raw/ur/`, `data/raw/poetry/`)
↓
Cleaning Pipeline (`data/cleaning/`)                 ← in progress
  Stage A clean  (normalize + filter)  → `data/clean/`
  Stage B dedup  (exact + MinHash LSH) → `data/dedup/`
  Stage C blend  (token-budget sample) → `data/processed/`
↓
Packaging (`data/package_dataset.py` → `data/dist/`)
↓
Continued Pretraining (~150M-token subset: ~135M Urdu + ~15M English replay)
↓
Poetry Fine Tuning (need more poetry data)
↓
vLLM
↓
Web App

Layout:

- `data/files/` — manual archives
- `data/downloaders/`, `data/extractors/` — populate `data/raw/`
- `data/cleaning/` — config-driven cleaning stages + `pipeline.yaml`
- `data/clean/<split>/<source>.jsonl.gz` + `clean_report.{json,md}`
- `data/dedup/<split>/<source>.jsonl.gz` + `dedup_report.{json,md}`
- `data/processed/<split>/<source>.jsonl.gz` + `blend_report.{json,md}`
- `data/dist/<split>/shards/*.jsonl.gz` + `manifest.json`
- `data/dist/stats.{json,md}` — token inventory

See `docs/cleaning.md` for the cleaning pipeline and `docs/status.md` for the
current handoff.
