# Sources

## General Urdu

- Wikipedia (HuggingFace `wikimedia/wikipedia`, config `20231101.ur`)
- Makhzan (zeerakahmed/makhzan)
- CC-100 Urdu (`cc-100.txt.xz`, document-level)
- UFAL Urdu monolingual (`ufal.gz`, sentence-level)
- Leipzig Corpora: newscrawl 2016, web 2015, wikipedia 2021 (sentence-level)

Note: the Leipzig "wikipedia 2021" set overlaps the HuggingFace Wikipedia
dump. Exact-text duplicates are removed during packaging
(`data/package_dataset.py`), but because Leipzig is sentence-level and the HF
dump is article-level, the overlap is only partially de-duplicated.

## Poetry

Schema (one record = one ghazal):

```json
{"poet": "Faiz", "form": "ghazal", "text": "...full poem..."}
```

Sources:

- Rekhta HF (`mahwizzzz/Urdu_Rekhta`) — `data/downloaders/download_rekhta_hf.py`
- Rekhta Ghazals GitHub (`amir9ume/urdu_ghazals_rekhta`) — `data/downloaders/download_ghazals_rekhta.py`

Both sources overlap (same Rekhta corpus). After packaging (2026-06-08), all
1,314 `rekhta_hf` records were exact-text duplicates of `ghazals_rekhta`; only
`ghazals_rekhta` appears in `data/dist/poetry/`. One Rekhta source is sufficient
unless dedup logic changes.

`form` is inferred from title/filename markers (`غزل`, `ghazal`), not structural
parsing.

### Poetry expansion (2026-12-23)

Added sources (all Urdu script; most are Rekhta scrapes, so they overlap):

| Source file | Downloader | Unit |
| --- | --- | --- |
| `rekhta_pranjalya_{ghazals,nazms,shers}` | `download_rekhta_pranjalya.py` (HF `Pranjalya/ghazals-nazms-shers-rekhta`, `ur` field, all + top poets merged) | poem / sher |
| `iqbal_kulliyat` | `download_iqbal_kulliyat.py` (HF `muneebable/Allama_Iqbal_Poetry-Kulliyat_e_qbal`) | poem, split heuristically |
| `khurram_couplets` | `download_poetry_couplets.py` (HF `Khurram123/urdu-poetry-mega-corpus`) | sher |
| `fizza_couplets` | `download_poetry_couplets.py` (GitHub `Fizza-Rubab/Poet-Ghazal-Dataset`) | sher |

Measured after `clean.py` + `dedup.py` (Llama 3.1 tokenizer, no special tokens):

| Source | Records kept | Tokens kept | Tokens before dedup |
| --- | ---: | ---: | ---: |
| ghazals_rekhta | 1,312 | 515,814 | 516,449 |
| rekhta_pranjalya_ghazals | 9,726 | 3,375,041 | 3,711,891 |
| rekhta_pranjalya_nazms | 2,583 | 1,241,685 | 1,259,624 |
| iqbal_kulliyat | 562 | 153,543 | 236,836 |
| rekhta_pranjalya_shers | 2,093 | 123,592 | 279,414 |
| khurram_couplets | 12,577 | 609,774 | 1,445,096 |
| fizza_couplets | 0 | 0 | 850,504 |
| **Total** | **28,853** | **6,019,449** | 8,299,814 |

Notes:

- Poetry dedup now also runs at the line (misra) level, so a standalone
  couplet already inside a kept poem is dropped (`dedup.poetry_lines` in
  `pipeline.yaml`). Whole-poem sources are processed before couplet sources.
- `fizza_couplets` is a strict subset of `khurram_couplets` (100% dropped);
  its downloader is kept only for provenance.
- Khurram's Latin-named "Allama Iqbal" bucket (12.5K couplets) is Iqbal's
  *Persian* poetry and is skipped in the downloader.
- `iqbal_kulliyat` has no poem boundaries in the source file; consecutive
  untitled ghazals can end up merged in one record. ~17 records contain
  Persian verses that Iqbal quotes inside Urdu books.
- Couplet sources are ~12% of poetry tokens; whole poems dominate, as intended.

Planned later: Ghalib, Iqbal, Faiz, Meer, Parveen Shakir (additional sources).

## Final datasets (2026-12-23)

Built in one cloud session; copies live in the project files under
`datasets-2026-12-23/` (data is not in git). Tokens are Llama 3.1 (measured with
the identical ungated `unsloth/Meta-Llama-3.1-8B` tokenizer, no special tokens).

### Poetry SFT set: `data/dist/poetry_final/` (`finalize_poetry.py`)

| Split | Records | Tokens |
| --- | ---: | ---: |
| train | 117,669 | 37,018,965 |
| eval | 2,331 | 752,346 |

| Source | Train tokens | Notes |
| --- | ---: | --- |
| rekhta_crawl_ghazals | 23.5M | `crawl_rekhta.py`, 71.4K ghazals |
| rekhta_crawl_nazms | 4.8M | 11.2K nazms |
| fineweb2_verse | 3.6M | verse mined from FineWeb-2 (~93% precision on a 30-sample check) |
| rekhta_pranjalya_ghazals | 3.3M | HF Pranjalya |
| rekhta_pranjalya_nazms | 1.2M | |
| ghazals_rekhta | 0.5M | original 1,314 ghazals |
| iqbal_kulliyat | 0.13M | |
| pranjalya shers + khurram couplets | 0.09M | almost all couplets were already inside crawled poems |

Leakage and quality:

- Eval = ~2% of whole poems, chosen by hashing the first misra (deterministic).
  **0** misras are shared between train and eval; 343 train records that
  shared a misra with an eval poem were removed.
- Eval misras were also scrubbed from the CPT corpus (133 documents dropped
  across the two runs).
- Quality gate drops: low_urdu, Persian, Punjabi, prose, Latin, HTML,
  mojibake, broken line splits. Almost all hits are FineWeb-2 verse; about 60
  Rekhta records were dropped (mostly Persian pieces Iqbal quotes).
- 7.2K misras still appear in more than one train record (poems sharing under
  half their lines, e.g. variants or tazmeen); kept on purpose.

### CPT corpus: `data/processed/general/` (`blend.py`)

| Source | Docs | Tokens |
| --- | ---: | ---: |
| FineWeb-2 urd_Arab | 107,909 | 169.0M |
| Urdu Wikipedia | 116,976 | 81.7M |
| Makhzan | 6,180 | 17.7M |
| English Wikipedia (replay) | 36,000 | 30.4M |
| **Total** | 267,065 | **298.9M** |

FineWeb-2 replaces the lost CC-100 / Leipzig / UFAL copies. Makhzan's share is
sized to the ~18M tokens it actually has.

### Packaged counts (2026-06-08)

| Split | Documents | Llama 3.1 tokens |
| --- | ---: | ---: |
| general | 9,211,178 | 2,660,078,368 |
| poetry | 1,314 | 516,839 |

Poetry is ~10% of the 5M-token low target. General far exceeds the 300M CPT
target — downsample before training. Full stats: `data/dist/stats.md`.

## Target Sizes

General Urdu (CPT):
300M tokens (chosen; budget allows 250–500M — see `docs/decisions.md`)

Poetry (SFT):
5-20M tokens

## Cleaning and blend (CPT subset)

The packaged corpus (~2.66B general tokens) is downsampled to a ~300M-token CPT
subset by the cleaning pipeline (`data/cleaning/`, see `docs/cleaning.md`).

Budget: 300M total = ~270M Urdu + ~30M English Wikimedia replay (10%, to reduce
catastrophic forgetting).

Urdu blend ratios (of the ~270M Urdu budget):

| Pool      | Ratio | Target tokens | Sources                              |
| --------- | ----: | ------------: | ------------------------------------ |
| Wikipedia |   30% |         ~81M | `wikipedia`                          |
| Makhzan   |   15% |       ~40.5M | `makhzan` (keep all, ~19M available) |
| Web       |   55% |      ~148.5M | `cc100` 70% / newscrawl 20% / ufal 10% |

Dropped sources: `leipzig_web` (27% Latin, noisiest) and `leipzig_wikipedia`
(redundant with the HF Wikipedia dump). English replay source: `wikipedia_en`
(`data/downloaders/download_en_wikipedia.py`).

Poetry passes through cleaning and dedup unchanged (kept whole for the separate
fine-tuning track).

### Poetry SFT format (Phase 1)

At training time, each poetry record is just its raw `text` — no metadata
prefix, no poet/form conditioning (see [phase1.md](phase1.md)). Phase 1 is a
free-form, unconditional poetry model.

```
{poem text}
```

The packaged JSONL in `data/dist/poetry/` keeps the raw schema
(`poet`, `form`, `text`) for provenance; a formatter script strips it down to
`text` before training.

## Pipeline

Two raw schemas:

- **General** (`data/raw/ur/`): `{"source", "text", "category"}` where
  `category` is `general`
- **Poetry** (`data/raw/poetry/`): `{"poet", "form", "text"}`

Steps:

1. General: downloaders (`data/downloaders/`) and extractors (`data/extractors/`)
   write per-source JSONL to `data/raw/ur/`.
2. Poetry: downloaders write per-source JSONL to `data/raw/poetry/`.
3. `python data/package_dataset.py` routes general vs poetry, de-duplicates
   exact texts, shards to gzipped JSONL under `data/dist/<split>/shards/`, and
   writes a `manifest.json` per split plus `data/dist/stats.json` and
   `data/dist/stats.md`.

Run order (see `docs/status.md` for full repro):

```bash
.venv/bin/python data/downloaders/download_rekhta_hf.py
.venv/bin/python data/downloaders/download_ghazals_rekhta.py
.venv/bin/python data/extractors/extract_cc100.py
.venv/bin/python data/extractors/extract_ufal.py
.venv/bin/python data/extractors/extract_leipzig.py
.venv/bin/python data/downloaders/download_makhzan.py
.venv/bin/python data/downloaders/download_ur_wikipedia.py
HF_TOKEN=... .venv/bin/python data/package_dataset.py
```

Token statistics use the Llama 3.1 tokenizer (gated: `HF_TOKEN` env or
`huggingface-cli login`). Use `--max-records` for a quick smoke test.
