# Decision Log

## 2026-12-24

Decision:
Switch the base model from Llama 3.1 8B to Gemma 4 31B (pretrained) and drop
the Urdu continued-pretraining stage for now. Fine-tune with QLoRA directly on
the poetry set, on Modal.

Reason:
Measured on our 2,331 held-out poems, Gemma 4 31B predicts Urdu poetry best of
10 open base models (1.42 bits/char vs Llama 3.1 8B's 1.96) and its tokenizer
needs half the tokens per Urdu word (1.52 vs 3.05). The base already writes
fluent Urdu, so CPT is not needed to start; it stays available if errors show.
Details: docs/base_model.md. This supersedes "Use Llama 3.1 8B" below.

---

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

---

## 2026-07-05

Decision:
Phase 1 ships a **foundation poetry model** (completion-style); instruction
tuning and a chat UI are Phase 2.

Reason:
A chat product ("generate poetry about X in style of Y") requires instruction
tuning and curated `(instruction, output)` data we do not have yet. Phase 1
proves Urdu poetry generation quality on a <$200 budget with CPT + poetry SFT,
published as an HF completion model. Phase 2 adds controllability once the base
model passes blind human eval.

---

Decision:
Poetry SFT uses a metadata-prefix format: `[poet:{slug}][form:{form}]\n{text}`.

Reason:
Gives soft stylistic conditioning without chat tokens. Same format at train
and inference time. Phase 2 instruction tuning can layer on top without
reformatting the poetry corpus.

---

## 2026-07-05 (budget revision)

Decision:
Raise the CPT token budget from 150M to **300M** (`target_general_tokens` in
`pipeline.yaml`). Blend ratios unchanged (30% Wikipedia / 15% Makhzan / 55% Web).

Reason:
Phase 1 training (~$35–65) leaves substantial headroom in the $200 project budget.
CPT cost scales roughly linearly (~$30–50 for 300M vs ~$15–25 for 150M). Doubling
the curated subset gives more Urdu exposure without training on the full noisy
2.66B corpus (~$215–270/epoch, out of budget). Quality-weighted ratios are
preserved; only the sample size increases. The full raw corpus remains excluded
due to cost and diminishing returns on QLoRA CPT.

---

## 2026-08-09

Decision:
Drop the `[poet:{slug}][form:{form}]` metadata-prefix format decided on
2026-07-05. Phase 1 poetry SFT now trains on raw poem `text` only —
unconditional, free-form generation, with no poet or form steering.
Superseded from `docs/phase1.md`, `docs/dataset.md`, `docs/vision.md`.

Reason:
While building the v0 char-LSTM baseline (`docs/v0-lstm.md`), the project's
foundation-model framing was made explicit at that scale: "a tiny foundation
model for Urdu poetry," not a poet-conditioned generator. Extending the same
logic to Phase 1 keeps both models directly comparable (same free-range
generation contract) and keeps the LLM's inference interface as plain
completion, with zero extra syntax to invent, document, or maintain. Style
and poet conditioning were always slated for Phase 2 instruction tuning;
this removes a redundant, weaker version of that capability from Phase 1.
`poet`/`form` fields remain in the raw corpus schema for provenance and
analysis — only the training-time formatting changes.
