# Project status (handoff)

Last updated: 2026-12-24

## Base model switched, fine-tuning on Modal (Dec 24, 2026)

- **Base model: Gemma 4 31B** (pretrained), chosen by a 10-model bake-off on the
  held-out poems: 1.42 bits/char vs Llama 3.1 8B's 1.96, and 1.52 vs 3.05 tokens
  per Urdu word. Write-up: `docs/base_model.md`; code and raw results:
  `eval/base_compare/`.
- **Llama and the CPT stage are gone from the plan** (Taimur, Dec 24). The
  fine-tune goes straight on the base. CPT configs and the rented-GPU shell
  runbook were removed; the CPT corpus and the stage-agnostic training code stay.
- **Compute is Modal** (`cloud/app.py`, volume `allama-bot`). Guide, measured
  throughput (~2,000 tokens/s on one H100) and cost (~$22 for the fine-tune):
  `docs/training.md`.
- **Poem playground** (`eval/playground.py`, `modal deploy cloud/app.py`): type a
  misra, see generations with radif/qafiya highlighting, a "copied from training"
  badge, and fine-tuned vs base side by side. The "old visualizer" Taimur
  remembered is not in the history of this repo or of the 2024 Allama-Bot repo,
  so this is new.
- **First full fine-tune done** (Dec 24, ~12:20 UTC): 2 epochs, eval loss
  2.80 to 2.30 nats/token (perplexity 16.5 to 10.0), ~$21 on one H100. On 12
  held-out prompts the tuned model keeps the radif on 96% of rhyme lines (base
  43%), copies no training lines and never adds poet names. Details:
  `docs/training.md` section 4.1. Adapter: `outputs/sft/adapter` on the volume.
- Next: Taimur reads samples in the playground; then the blind A/B
  (`eval/make_ab.py`), and a meter (bahr) check if outputs look good.
- Tests: 45 pass (`python -m pytest tests/`), including the CPU end-to-end run
  with a tiny Gemma-shaped model (`ALLAMA_SLOW_TESTS=1`).

## Where things stand (Dec 23, 2026, end of day)

- **Both training datasets are built** (see `docs/dataset.md`, "Final
  datasets"): poetry SFT set of **37.0M train / 0.75M eval tokens** with no
  misra shared between splits, and a **298.9M-token CPT corpus** (FineWeb-2,
  Urdu Wikipedia, Makhzan, 10% English replay) scrubbed of eval poems.
- Copies are in the project files under `datasets-2026-12-23/`; the Rekhta
  crawl cache is under `poetry-corpus-2026-12-23/rekhta_crawl_cache/`.
- Next: training prep (SFT formatter, eval prompts, QLoRA configs), then CPT.

## Training prep done (Dec 23, 2026, evening)

- `training/` (prepare_data, train, merge), `configs/` (CPT, SFT, smoke tests),
  `eval/` (28 fixed prompts, generation, auto metrics, perplexity, blind A/B
  sheet + scoring) and `scripts/run_gpu_pipeline.sh`. Guide: `docs/training.md`.
- Tested on CPU: 43 unit tests plus an opt-in end-to-end run on a tiny model
  (`ALLAMA_SLOW_TESTS=1`), including a check that merged weights match
  base + adapter.
- Measured: CPT 298.5M tokens (~2,324 steps), poetry 37.25M tokens (~581
  steps/epoch). Llama 3's tokenizer spends ~3.1 tokens per Urdu word.
- Estimated cost for one clean pass on an A100 80GB: ~$71-81 (~35 h). Not run
  yet: needs a GPU rental, which needs Taimur's OK.

## Earlier notes (Dec 2026)

- **Code restored.** Commit c07a3bb ("delete everything again lol", 2026-08-25)
  removed every file from `master`. This branch restores the tree exactly as it
  was at 48d551a (2026-08-09): data pipeline, cleaning stages, tests, docs and
  the v0 char-LSTM baseline (`scripts/lstm_poetry/`).
- **Tests pass.** `python -m pytest tests/` gives 20 passed (normalize, filters,
  blend) on Python 3.13 with `requirements.txt` installed. All modules compile
  and the four pipeline entry points (`clean.py`, `dedup.py`, `blend.py`,
  `package_dataset.py`) load and print `--help`.
- **Data is not in the repo.** `data/files/`, `data/raw/` and `data/dist/`
  (~2.66B general tokens, ~517K poetry tokens) were only ever on the original
  laptop and were never pushed to S3. If that copy is gone, the corpus must be
  rebuilt with the commands under "Reproducing from scratch" below.
- **No progress since August.** Nothing below this section has changed since
  the last update: the full-scale cleaning run has not happened, poetry is
  still ~517K tokens against a 5-20M target, and training has not started.
- **v0 LSTM:** code is written (`docs/v0-lstm.md`); there is no record in the
  repo of a training run or saved samples (`docs/v0-lstm-samples.md` does not
  exist yet).

## Current stage

**Phase 1: Poetry Base** — see [phase1.md](phase1.md) for the full spec.

We are building a **foundation Urdu poetry model** (completion-style, not a
chatbot). Instruction tuning and a chat UI are deferred to Phase 2. Poetry SFT
is unconditional: raw poem text, no poet/form prefix (decision of 2026-08-09).

**Data pipeline:** cleaning code is implemented (`data/cleaning/`, see
`docs/cleaning.md`) and validated on smoke samples. The **full-scale cleaning
run has not been executed yet** — that is the next action once the raw corpus
is available. After that: package the processed subset, expand poetry data,
then training-prep.

The pipeline downsamples the ~2.66B-token corpus to a ~300M-token CPT subset
(~270M Urdu + ~30M English Wikimedia replay) via four stages: clean (normalize +
filter) -> dedup (exact + MinHash/LSH) -> blend (token-budget sampling) ->
package.

## What existed on the original machine (not in git)

| Path | Contents |
| --- | --- |
| `data/files/` | Manual source archives (~1.5 GB). Not in git. |
| `data/raw/ur/` | Per-source general JSONL (extracted/downloaded). |
| `data/raw/poetry/` | Per-source poetry JSONL (`rekhta_hf`, `ghazals_rekhta`). |
| `data/dist/` | Packaged, sharded, deduped training corpora + stats. |
| `data/cleaning/` | Cleaning pipeline code + `pipeline.yaml` (clean/dedup/blend). |
| `data/clean/`, `data/dedup/`, `data/processed/` | Cleaning-stage outputs (created when the stages run). |
| `data/.cache/` | Cloned Makhzan + ghazals_rekhta repos. |
| `.venv/` | Python env with `requirements.txt` installed. |

The repo lives at `github.com/taimurshaikh/Allama-Bot-2`. Data must be staged separately (e.g. S3 per `docs/decisions.md`) for cloud agents or GPU boxes to use it.

## Packaged corpus (`data/dist/`)

Generated by `python data/package_dataset.py` on 2026-06-08. Token counts use **Llama 3.1 8B** tokenizer. See `data/dist/stats.md` and `data/dist/stats.json` for full breakdown.

| Split | Documents | Tokens | Shards |
| --- | ---: | ---: | ---: |
| `general/` | 9,211,178 | 2,660,078,368 | 93 |
| `poetry/` | 1,314 | 516,839 | 1 |

117,249 exact-text duplicates removed globally during packaging.

### Tokens by category

| Category | Tokens | Documents |
| --- | ---: | ---: |
| Web (cc100, ufal, leipzig_web) | 2,419,819,577 | 7,707,395 |
| Wikipedia (HF + leipzig_wikipedia) | 144,912,779 | 497,557 |
| News (leipzig_newscrawl) | 76,664,576 | 999,960 |
| Makhzan | 18,681,436 | 6,266 |
| Poetry | 516,839 | 1,314 |

### vs training targets (`docs/dataset.md`)

- **General CPT target:** 300M tokens. Corpus is **~2.66B** — far above target; **downsample** before continued pretraining (CC-100 alone is ~2.15B tokens).
- **Poetry target:** 5–20M tokens. As of 2026-12-23 the rebuilt poetry split is **~6.0M tokens** after clean + dedup (see `docs/dataset.md`, "Poetry expansion"). The general split above is still the June figure.

## Poetry redundancy (important)

Both Rekhta downloaders were run, but packaging dedup found **identical poem text** across sources:

- `ghazals_rekhta.jsonl` — 1,314 records kept in `data/dist/poetry/`
- `rekhta_hf.jsonl` — all 1,314 records dropped as exact-text dupes (processed after ghazals alphabetically)

The files differ in metadata (`poet` slug vs display name) but not in `text`. For future collection, **one Rekhta source is enough** unless text normalization improves cross-source matching.

`form: "ghazal"` is inferred from titles/filenames containing `غزل` / `ghazal`, not from structural analysis (meter, radif, couplets).

## Schemas

**General** (`data/raw/ur/`, sharded in `data/dist/general/`):

```json
{"source": "wikipedia", "text": "...", "category": "general"}
```

**Poetry** (`data/raw/poetry/`, sharded in `data/dist/poetry/`):

```json
{"poet": "faiz-ahmad-faiz", "form": "ghazal", "text": "...full poem..."}
```

## Reproducing from scratch

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt

# HF auth (gated Llama 3.1 tokenizer for stats in packaging)
export HF_TOKEN=...   # must have accepted meta-llama/Llama-3.1-8B license

# Poetry
.venv/bin/python data/downloaders/download_rekhta_hf.py
.venv/bin/python data/downloaders/download_ghazals_rekhta.py
.venv/bin/python data/downloaders/download_rekhta_pranjalya.py
.venv/bin/python data/downloaders/download_iqbal_kulliyat.py
.venv/bin/python data/downloaders/download_poetry_couplets.py

# General (manual archives must be in data/files/)
.venv/bin/python data/extractors/extract_cc100.py      # slow, ~2.2M docs
.venv/bin/python data/extractors/extract_ufal.py
.venv/bin/python data/extractors/extract_leipzig.py
.venv/bin/python data/downloaders/download_makhzan.py
.venv/bin/python data/downloaders/download_ur_wikipedia.py

# Package
.venv/bin/python data/package_dataset.py
```

Quick validation: `python data/package_dataset.py --max-records 20000`

## Phase 1 prerequisites

| Prerequisite | Status |
| --- | --- |
| Raw corpus available (local copy or rebuilt) | Unknown: only on original laptop |
| Cleaning pipeline run at full scale | Not yet run |
| Poetry corpus expanded to 5–20M tokens | ~6.0M after dedup (2026-12-23); 10M+ needs FineWeb-2 mining or a Rekhta crawl |
| Poetry SFT formatter (strip to raw `text`, no conditioning) | Not implemented |
| v0 LSTM baseline trained + samples saved | Code only |
| Eval prompt set (`eval/prompts.jsonl`) | Not created |
| Training configs (`configs/`) | Reserved, not written |

## Suggested next tasks (priority order)

0. **Locate or rebuild the raw corpus** — confirm `data/raw/` / `data/dist/`
   still exist locally; if so, upload to S3 so it is no longer a single copy.
1. **Run the cleaning pipeline at full scale** — `download_en_wikipedia.py`, then
   `clean.py` -> `dedup.py` -> `blend.py`, then package the processed subset
   (`docs/cleaning.md` has the run order). Review each stage's report. Dedup is
   memory-intensive; run in the background like the original packaging.
2. **Poetry expansion** — small HF/GitHub sets are done (~6.0M tokens). Next options: mine FineWeb-2 `urd_Arab` for poetry, or a polite Rekhta crawl.
3. **Training-prep** — poetry SFT formatter, eval prompts, QLoRA configs per
   [phase1.md](phase1.md).
4. **Phase 1 training** — Urdu CPT, then poetry SFT; blind eval vs base Llama.
5. **Publish** — HF model repo, model card, completion demo (Gradio Space).
6. **S3 upload** — push `data/dist/` (or processed output) per decision log.

## Key code entry points

- `data/common.py` — general schema helpers (`word_count`, `urdu_char_ratio`)
- `data/poetry/common.py` — poetry schema, `poet_to_slug`, `form_from_title`
- `data/package_dataset.py` — shard, dedup, token stats, manifests
- `data/downloaders/` — remote sources (Wikipedia, Makhzan, Rekhta, English replay)
- `data/extractors/` — local archives in `data/files/`
- `data/cleaning/pipeline.yaml` — cleaning config (thresholds, policies, ratios)
- `data/cleaning/clean.py` / `dedup.py` / `blend.py` — cleaning stages A/B/C
- `data/cleaning/normalize_text.py` / `filters.py` — Urdu normalization + quality filters
- `tests/cleaning/` — unit tests for normalize, filters, blend (20 tests)
- `scripts/lstm_poetry/` — v0 char-LSTM baseline (`requirements-lstm.txt`)
