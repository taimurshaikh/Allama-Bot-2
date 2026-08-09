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

Planned later: Ghalib, Iqbal, Faiz, Meer, Parveen Shakir (additional sources).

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
