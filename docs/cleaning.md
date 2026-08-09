# Cleaning pipeline

Turns the raw corpus into a ~300M-token continued-pretraining (CPT) subset:
~270M Urdu + ~30M English Wikimedia replay. Config-driven, single-machine, and
reproducible. Every stage writes to a new directory and emits an auditable
report (`*.json` + `*.md`).

## Stages

```
data/raw/ur/ + data/raw/poetry/
        |
        v  Stage A: clean.py   (normalize + quality filter)
data/clean/<split>/<source>.jsonl.gz        + clean_report
        |
        v  Stage B: dedup.py   (exact + MinHash/LSH near-dup)
data/dedup/<split>/<source>.jsonl.gz        + dedup_report
        |
        v  Stage C: blend.py   (token-budget sampling)
data/processed/<split>/<source>.jsonl.gz    + blend_report
        |
        v  Stage D: package_dataset.py
data/dist/<split>/shards/*.jsonl.gz + manifest.json + stats
```

Splits: `general` (schema `{source, text, category}`) and `poetry` (schema
`{poet, form, text}`).

## Config

Everything is driven by `data/cleaning/pipeline.yaml` (parsed into typed
dataclasses in `data/cleaning/config.py`). Override with `--config`.

Key knobs:

- `normalize` - Unicode form, Arabic->Urdu letter canonicalization, tatweel and
  zero-width stripping, diacritics (`general` strips for prose, keeps for
  poetry), digit unification, punctuation, URL/email stripping.
- `filters` - Gopher/MassiveText-style thresholds (min words/chars, Urdu-script
  ratio, digit ratio, symbol ratio, mean word length, repetition). `poetry_filters`
  relaxes these (radif repetition is expected; shers are short).
- `dedup.near` - MinHash params (word 5-grams, 128 perms, Jaccard 0.85).
- `sources` - per-source `policy` (keep_all | cap | drop), `pool`, `lang`
  (`ur`/`en`), and filter `overrides`.
- `blend` - `target_general_tokens`, `english_fraction`, pool `ratios`, and
  `web_subcaps`.

## Stage A: clean (`data/cleaning/clean.py`)

Normalizes each document (`normalize_text.py`) then applies quality filters
(`filters.py`). English replay (`lang: en`) only gets script-agnostic cleanup
and skips the Urdu-script ratio check. `policy: drop` sources are skipped
entirely (`leipzig_web`, `leipzig_wikipedia`). Rejected docs are counted by
reason in `clean_report.md`.

## Stage B: dedup (`data/cleaning/dedup.py`)

Global within each split: blake2b exact-dedup, then MinHash/LSH near-dup. Docs
with fewer words than the shingle size are exact-deduped only. Sources are
streamed longest-document-first so the kept cluster representative tends to be
the richer one. This is where the redundant `rekhta_hf` poetry is dropped (it is
exact-identical to `ghazals_rekhta`).

Note: near-dedup builds an in-memory LSH index. For the full corpus this is the
most memory-intensive stage; reduce scope or run on a higher-RAM machine if
needed (`dedup.near.enabled: false` disables it).

## Stage C: blend (`data/cleaning/blend.py`)

Computes a per-source token cap from the budget, reservoir-samples each source
(memory-bounded, seeded), shuffles, and tokenizes (Llama 3.1) until the cap is
hit. Poetry is copied through untouched. See `docs/dataset.md` for the ratios.

## Stage D: package

Reuses the existing packager pointed at `data/processed/`:

```bash
HF_TOKEN=... .venv/bin/python data/package_dataset.py \
  --raw-ur-dir data/processed/general \
  --raw-poetry-dir data/processed/poetry \
  --dist-dir data/dist \
  --no-dedup
```

`--no-dedup` because Stage B already deduplicated.

## Run order

```bash
# One-time: English replay source (capped, streamed).
.venv/bin/python data/downloaders/download_en_wikipedia.py

# Cleaning stages.
.venv/bin/python data/cleaning/clean.py
.venv/bin/python data/cleaning/dedup.py
HF_TOKEN=... .venv/bin/python data/cleaning/blend.py

# Package the processed subset.
HF_TOKEN=... .venv/bin/python data/package_dataset.py \
  --raw-ur-dir data/processed/general \
  --raw-poetry-dir data/processed/poetry \
  --dist-dir data/dist --no-dedup
```

Smoke test (fast, per-source caps): add `--max-records 5000` to each cleaning
stage.

## Tests

```bash
.venv/bin/python -m pytest tests/cleaning/
```

Covers normalization (letter canonicalization, diacritic/zero-width stripping,
digit unification), filters (junk rejection, Urdu-ratio gating), and blend
budget logic.
