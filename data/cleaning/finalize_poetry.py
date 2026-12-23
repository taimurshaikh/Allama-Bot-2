"""Stage E (poetry only): quality gate, leakage-free eval split, final package.

Runs after ``clean.py`` and ``dedup.py``. Reads ``data/dedup/poetry/`` and
writes the training-ready poetry dataset to ``data/dist/poetry_final/``:

- ``train.jsonl.gz`` and ``eval.jsonl.gz``: ``{"text", "poet", "form", "source"}``
  (training uses only ``text``; the rest is provenance).
- ``report.json`` / ``report.md``: drops by reason and source, a sample of each
  drop reason, leakage checks, and token counts.

Quality gate (poetry-specific, on top of the clean-stage filters):

- ``html``: tag or entity remnants.
- ``latin`` / ``devanagari`` / ``mojibake``: Roman Urdu, Hindi script or broken
  encoding mixed into the poem.
- ``persian``: no common Urdu function words but several Persian ones.
- ``punjabi``: Shahmukhi Punjabi function words outnumber Urdu ones.
- ``long_line``: a line longer than ``MAX_LINE_WORDS`` (merged misras or prose).
- ``fragmented``: most lines are a single word (broken line splitting).
- ``prose``: most lines contain a full stop (``۔``); verse lines rarely do.
- ``low_urdu``: fewer than ``MIN_URDU_MARKERS_PER_LINE`` common Urdu function
  words per line (Persian, Pashto, Saraiki and lists that slip the checks above).
- ``too_few_lines``: fewer than two lines.

Eval split: a deterministic ~``EVAL_PCT``% of whole poems (never couplets)
chosen by hashing the poem's first misra. Any train record that shares a misra
with an eval poem, or has word 5-gram Jaccard >= ``EVAL_NEAR_JACCARD`` with one,
is dropped from train so the eval set measures generalisation, not recall.

The same eval misras are also scrubbed from the blended general CPT corpus
(``--scrub-general-dir``, default ``data/processed/general``): a general
document is dropped if any of its lines is an eval misra, so continued
pretraining never sees the held-out poems either.

Usage::

    python data/cleaning/finalize_poetry.py --tokenizer unsloth/Meta-Llama-3.1-8B
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasketch import MinHash, MinHashLSH

from common import read_jsonl
from config import load_config
from dedup import _ordered_sources, _source_from_path, poetry_line_key, poetry_line_keys
from report import md_table, save_report

DATA_DIR = Path(__file__).resolve().parents[1]
DEDUP_DIR = DATA_DIR / "dedup" / "poetry"
OUT_DIR = DATA_DIR / "dist" / "poetry_final"
GENERAL_DIR = DATA_DIR / "processed" / "general"

MAX_LINE_WORDS = 30
MIN_URDU_MARKERS_PER_LINE = 0.3
EVAL_PCT = 2.0
EVAL_NEAR_JACCARD = 0.5
COUPLET_SOURCES = {"rekhta_pranjalya_shers", "khurram_couplets", "fizza_couplets"}

_HTML_RE = re.compile(r"<\s*/?\s*[a-zA-Z][^>]*>|&[a-zA-Z]{2,8};|&#\d+;")
_LATIN_RE = re.compile(r"[A-Za-z]")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
_MOJIBAKE_RE = re.compile(r"[\u00c0-\u00ff\ufffd]")
_URDU_MARKERS = frozenset(
    "ہے ہیں ہو تھا تھی تھے کا کی کے میں نے سے کو کیا نہیں بھی تو یہ وہ اور "
    "رہا رہی رہے گا گی گے جب کب کہاں تم میرا تیرا مرا ترا مری تری مرے ترے".split()
)
_PERSIAN_MARKERS = frozenset("است را از چو اندر نیست ہست هست بود کجا ای".split())
_PUNJABI_MARKERS = frozenset(
    "وچ نوں نال دا ہور ایہہ کیتا سانوں تینوں مینوں ساڈے تہاڈے جیہڑا جیہڑے کدی ویکھ".split()
)


def quality_reason(text: str) -> str:
    """Return the first failing quality check for a poem, or ``""``."""
    lines = [line for line in text.split("\n") if line.strip()]
    if len(lines) < 2:
        return "too_few_lines"
    if _HTML_RE.search(text):
        return "html"
    if _DEVANAGARI_RE.search(text):
        return "devanagari"
    if _MOJIBAKE_RE.search(text):
        return "mojibake"
    non_space = sum(1 for c in text if not c.isspace())
    if non_space and len(_LATIN_RE.findall(text)) / non_space > 0.02:
        return "latin"
    words = text.split()
    if (
        not any(w in _URDU_MARKERS for w in words)
        and sum(w in _PERSIAN_MARKERS for w in words) >= 2
    ):
        return "persian"
    pa = sum(w in _PUNJABI_MARKERS for w in words)
    ur = sum(w in _URDU_MARKERS for w in words)
    if pa >= 2 and 2 * pa >= ur:
        return "punjabi"
    lengths = [len(line.split()) for line in lines]
    if max(lengths) > MAX_LINE_WORDS:
        return "long_line"
    if len(lines) >= 4 and sum(n == 1 for n in lengths) / len(lines) > 0.6:
        return "fragmented"
    if sum("\u06d4" in line or line.rstrip().endswith(".") for line in lines) / len(lines) > 0.5:
        return "prose"
    # Very short lines (children's verse, free verse) legitimately carry few
    # function words, so the check only applies to full-length lines.
    if sum(lengths) / len(lines) >= 4 and ur / len(lines) < MIN_URDU_MARKERS_PER_LINE:
        return "low_urdu"
    return ""


def _minhash(text: str, num_perm: int = 128, k: int = 5) -> MinHash | None:
    words = text.split()
    if len(words) < k:
        return None
    m = MinHash(num_perm=num_perm)
    for i in range(len(words) - k + 1):
        m.update(" ".join(words[i : i + k]).encode("utf-8"))
    return m


def _is_eval(text: str) -> bool:
    first = next((line for line in text.split("\n") if line.strip()), "")
    h = int(hashlib.blake2b(poetry_line_key(first).encode(), digest_size=8).hexdigest(), 16)
    return (h % 10_000) < EVAL_PCT * 100


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def scrub_general(general_dir: Path, eval_keys: set[str], min_words: int) -> dict[str, dict[str, int]]:
    """Drop general documents containing any eval misra; rewrite files in place."""
    stats: dict[str, dict[str, int]] = {}
    if not general_dir.exists():
        return stats
    for path in sorted(general_dir.glob("*.jsonl.gz")):
        tmp = path.with_suffix(".tmp")
        kept = dropped = 0
        with gzip.open(tmp, "wt", encoding="utf-8") as out:
            for rec in read_jsonl(path):
                if any(k in eval_keys for k in poetry_line_keys(rec["text"], min_words)):
                    dropped += 1
                    continue
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept += 1
        tmp.replace(path)
        stats[_source_from_path(path)] = {"kept": kept, "dropped": dropped}
    return stats


def finalize(
    in_dir: Path, out_dir: Path, tokenizer_name: str, seed: int, general_dir: Path | None = None
) -> dict:
    cfg = load_config()
    min_words = cfg.dedup.poetry_lines.min_words
    drops: dict[str, Counter] = defaultdict(Counter)
    samples: dict[str, list[str]] = defaultdict(list)
    kept: list[dict] = []
    inputs: Counter = Counter()

    for path in _ordered_sources(in_dir):
        source = _source_from_path(path)
        for rec in read_jsonl(path):
            inputs[source] += 1
            reason = quality_reason(rec["text"])
            if reason:
                drops[source][reason] += 1
                if len(samples[reason]) < 3:
                    samples[reason].append(f"[{source}] " + rec["text"][:160].replace("\n", " / "))
                continue
            kept.append({"text": rec["text"], "poet": rec.get("poet", ""), "form": rec.get("form", ""), "source": source})

    # Eval split: whole poems only.
    eval_rows = [r for r in kept if r["source"] not in COUPLET_SOURCES and _is_eval(r["text"])]
    eval_ids = {id(r) for r in eval_rows}
    eval_keys = {k for r in eval_rows for k in poetry_line_keys(r["text"], min_words)}
    lsh = MinHashLSH(threshold=EVAL_NEAR_JACCARD, num_perm=128)
    for i, r in enumerate(eval_rows):
        m = _minhash(r["text"])
        if m is not None:
            lsh.insert(str(i), m)

    train_rows, leak_line, leak_near = [], Counter(), Counter()
    for r in kept:
        if id(r) in eval_ids:
            continue
        if any(k in eval_keys for k in poetry_line_keys(r["text"], min_words)):
            leak_line[r["source"]] += 1
            continue
        m = _minhash(r["text"])
        if m is not None and lsh.query(m):
            leak_near[r["source"]] += 1
            continue
        train_rows.append(r)

    # Verification: no shared misra between splits (must be 0 by construction).
    train_keys = Counter(k for r in train_rows for k in set(poetry_line_keys(r["text"], min_words)))
    shared_with_eval = sum(1 for k in eval_keys if k in train_keys)
    repeated_in_train = sum(1 for c in train_keys.values() if c > 1)

    general_scrub = scrub_general(general_dir, eval_keys, min_words) if general_dir else {}

    random.Random(seed).shuffle(train_rows)
    _write(out_dir / "train.jsonl.gz", train_rows)
    _write(out_dir / "eval.jsonl.gz", eval_rows)

    from tokenizers import Tokenizer

    tok = Tokenizer.from_pretrained(tokenizer_name)

    def ntok(rows: list[dict]) -> int:
        total = 0
        for i in range(0, len(rows), 2000):
            batch = [r["text"] for r in rows[i : i + 2000]]
            total += sum(len(e.ids) for e in tok.encode_batch(batch, add_special_tokens=False))
        return total

    by_source = {}
    for split, rows in (("train", train_rows), ("eval", eval_rows)):
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            groups[r["source"]].append(r)
        by_source[split] = {s: {"records": len(g), "tokens": ntok(g)} for s, g in sorted(groups.items())}

    total_lines = sum(r["text"].count("\n") + 1 for r in train_rows)
    return {
        "stage": "finalize_poetry",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "tokenizer": tokenizer_name,
        "inputs": dict(inputs),
        "quality_drops": {s: dict(c) for s, c in drops.items()},
        "quality_samples": dict(samples),
        "eval": {"pct": EVAL_PCT, "near_jaccard": EVAL_NEAR_JACCARD},
        "leakage_removed_from_train": {"shared_misra": dict(leak_line), "near_dup": dict(leak_near)},
        "check_shared_misras_train_eval": shared_with_eval,
        "general_scrub": general_scrub,
        "check_misras_repeated_within_train": repeated_in_train,
        "train_lines": total_lines,
        "by_source": by_source,
        "totals": {
            split: {
                "records": sum(v["records"] for v in d.values()),
                "tokens": sum(v["tokens"] for v in d.values()),
            }
            for split, d in by_source.items()
        },
    }


def render_markdown(r: dict) -> str:
    scrub = r["general_scrub"]
    scrub_total = sum(v["dropped"] for v in scrub.values())
    scrub_detail = ", ".join(f"{k}={v['dropped']}" for k, v in scrub.items()) or "not run"
    out = ["# Final poetry dataset", "", f"- Generated: {r['created_at']}", f"- Tokenizer: `{r['tokenizer']}`", ""]
    out += ["## Totals", ""]
    out.append(md_table(["Split", "Records", "Tokens"], [[s, v["records"], v["tokens"]] for s, v in r["totals"].items()]))
    out += ["", "## By source", ""]
    rows = []
    for s in r["inputs"]:
        tr = r["by_source"]["train"].get(s, {"records": 0, "tokens": 0})
        ev = r["by_source"]["eval"].get(s, {"records": 0, "tokens": 0})
        q = sum(r["quality_drops"].get(s, {}).values())
        lk = r["leakage_removed_from_train"]["shared_misra"].get(s, 0) + r["leakage_removed_from_train"]["near_dup"].get(s, 0)
        rows.append([s, r["inputs"][s], q, lk, tr["records"], tr["tokens"], ev["records"], ev["tokens"]])
    out.append(md_table(["Source", "In", "Quality drops", "Leak drops", "Train recs", "Train tokens", "Eval recs", "Eval tokens"], rows))
    out += ["", "## Quality drops by reason", ""]
    reasons = Counter()
    for c in r["quality_drops"].values():
        reasons.update(c)
    out.append(md_table(["Reason", "Records", "Example"], [[k, v, (r["quality_samples"].get(k) or [""])[0]] for k, v in reasons.most_common()]))
    out += [
        "",
        "## Leakage checks",
        "",
        f"- Misras shared between train and eval: **{r['check_shared_misras_train_eval']}** (must be 0)",
        f"- Misras appearing in more than one train record: {r['check_misras_repeated_within_train']}",
        f"- Train records removed for sharing a misra with eval: {sum(r['leakage_removed_from_train']['shared_misra'].values())}",
        f"- Train records removed as near-duplicates of eval (Jaccard >= {r['eval']['near_jaccard']}): {sum(r['leakage_removed_from_train']['near_dup'].values())}",
        f"- General CPT documents dropped for containing an eval misra: {scrub_total} ({scrub_detail})",
    ]
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in-dir", type=Path, default=DEDUP_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--tokenizer", default=None, help="HF tokenizer id; defaults to pipeline.yaml (gated).")
    parser.add_argument("--scrub-general-dir", type=Path, default=GENERAL_DIR)
    args = parser.parse_args()
    cfg = load_config()
    report = finalize(
        args.in_dir, args.out_dir, args.tokenizer or cfg.tokenizer, cfg.seed, args.scrub_general_dir
    )
    save_report(args.out_dir / "report", report, render_markdown(report))
    print(render_markdown(report))


if __name__ == "__main__":
    main()
