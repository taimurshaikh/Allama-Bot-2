# Decision Log

## 2026-06-07

Decision:
Use Llama 3.1 8B.

Reason:
Strong open-source base model.
Fits budget constraints.

---

Decision:
Store datasets in S3.

Reason:
Cheap and scalable.

---

Decision:
Use vLLM for inference.

Reason:
Easy to use and scalable.

---

## 2026-06-08

Decision:
Unified JSONL schemas for general (`source`, `text`, `category`) and poetry
(`poet`, `form`, `text`).

Reason:
Simple ingestion; poetry preserves line breaks; packaging routes by directory
and schema.

---

Decision:
Package into sharded `jsonl.gz` + per-split `manifest.json`; token stats via
Llama 3.1 tokenizer.

Reason:
Solo-project-friendly layout; stats align with training model; manifests give
reproducibility without over-engineering.

---

Decision:
Exact-text dedup at packaging time (global across all sources).

Reason:
Cheap overlap handling (Rekhta dupes, partial Wikipedia/Leipzig overlap).
117k dupes removed in first full run.

---

## 2026-06-15

Decision:
Cap the CPT corpus at a ~150M-token budget (~135M Urdu + ~15M English replay)
instead of training on the full ~2.66B tokens.

Reason:
QLoRA on a frozen 8B base saturates well below billions of tokens; the full
corpus would cost ~$215-270 per epoch on the cheapest GPU and risks catastrophic
forgetting. 150M lands the run at roughly $15-25 and stays inside the project
budget. English Wikimedia replay (10%) mitigates forgetting of the base model's
English ability.

---

Decision:
Add a config-driven cleaning pipeline (`data/cleaning/`) with four stages:
normalize+filter (clean) -> dedup -> blend -> package. Each stage writes a new
directory and an auditable report.

Reason:
Quality varies sharply by source; the 2.66B headline is inflated by noisy CC-100
and sentence-fragment corpora. Declarative `pipeline.yaml` keeps thresholds and
per-source policy versioned and reproducible.

---

Decision:
Drop `leipzig_web` and `leipzig_wikipedia` entirely; cap CC-100 within the web
pool; keep all Makhzan and (sampled) Wikipedia.

Reason:
`leipzig_web` is 27% Latin and noisiest; `leipzig_wikipedia` is redundant with
the HF Wikipedia dump. Makhzan and Wikipedia are the highest-quality
document-level Urdu.

---

Decision:
Urdu normalization strips diacritics and zero-width chars for general prose,
keeps diacritics for poetry, and canonicalizes Arabic letterforms to Urdu.

Reason:
Consistent tokenization for prose; poetry needs harakat for meter and
pronunciation. Arabic vs Urdu yeh/kaf/heh otherwise fragment identical words.

---

Decision:
Near-duplicate removal via MinHash/LSH (word 5-grams, 128 perms, Jaccard 0.85),
streamed longest-document-first.

Reason:
Exact-match misses reposted web articles. MinHash is single-machine and cheap;
longest-first ordering approximates keep-longest without holding all signatures
in memory.
