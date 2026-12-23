"""Stage B: exact and near-duplicate removal.

Two tiers run globally within each split:

1. Exact: a blake2b digest of the text drops byte-identical documents (this is
   what removes the redundant ``rekhta_hf`` poetry, which duplicates
   ``ghazals_rekhta``).
2. Poetry lines (poetry split only): every line (misra) is reduced to a
   spacing-, diacritic- and punctuation-free key. A record is dropped when at
   least ``max_seen_frac`` of its lines were already kept from an earlier
   record. Whole-poem sources are streamed before couplet sources, so a
   standalone sher already inside a kept poem is the copy that goes.
3. Near: word 5-gram MinHash + LSH drops documents whose Jaccard similarity
   exceeds the threshold (reposted web articles, partial overlaps).

Documents are streamed source-by-source in longest-document-first order so the
representative kept within a near-duplicate cluster tends to be the richer one
(a memory-bounded approximation of strict "keep longest"). Documents with fewer
words than the shingle size are deduplicated exactly only.

Usage::

    python data/cleaning/dedup.py
    python data/cleaning/dedup.py --max-records 5000     # smoke test
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasketch import MinHash, MinHashLSH

from common import GENERAL, POETRY, read_jsonl, word_count
from config import PipelineConfig, load_config
from report import md_table, save_report

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional.
    def tqdm(iterable, **_kwargs):  # type: ignore[misc]
        return iterable

DATA_DIR = Path(__file__).resolve().parents[1]
CLEAN_DIR = DATA_DIR / "clean"
DEDUP_DIR = DATA_DIR / "dedup"

# Longest-document-first processing order. Earlier = more likely to be kept as
# the cluster representative. Unlisted sources fall in the middle.
_SOURCE_PRIORITY = {
    "makhzan": 0,
    "wikipedia": 1,
    "wikipedia_en": 2,
    "cc100": 3,
    "leipzig_newscrawl": 4,
    "ufal": 5,
    # Poetry: whole poems first, then standalone couplets, so line-level dedup
    # keeps the in-context copy of a sher.
    "ghazals_rekhta": 0,
    "rekhta_hf": 1,
    "rekhta_pranjalya_ghazals": 2,
    "rekhta_pranjalya_nazms": 3,
    "iqbal_kulliyat": 4,
    "rekhta_crawl_ghazals": 2,
    "rekhta_crawl_nazms": 3,
    "fineweb2_verse": 5,
    "rekhta_pranjalya_shers": 10,
    "khurram_couplets": 11,
    "fizza_couplets": 12,
}

# Everything that is not an Arabic-script letter: spaces, punctuation, digits,
# harakat (U+064B-U+065F, U+0670), takhallus mark (U+0614), and other marks.
_NON_LETTER_RE = re.compile(r"[^\u0621-\u063a\u0641-\u064a\u0671-\u06d3]")


def _source_from_path(path: Path) -> str:
    """Derive a source id from a JSONL filename stem."""
    name = path.name
    for suffix in (".jsonl.gz", ".jsonl"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def _ordered_sources(split_dir: Path) -> list[Path]:
    """Return source files ordered longest-document-first by priority."""
    paths = [p for p in split_dir.glob("*.jsonl*") if p.suffix in {".jsonl", ".gz"}]
    return sorted(paths, key=lambda p: (_SOURCE_PRIORITY.get(_source_from_path(p), 50), p.name))


def _text_digest(text: str) -> bytes:
    """Compact digest for exact-text dedup."""
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def _minhash(text: str, num_perm: int, shingle_size: int) -> MinHash | None:
    """Build a MinHash over word n-gram shingles, or None if too few words."""
    words = text.split()
    if len(words) < shingle_size:
        return None
    shingles = {
        " ".join(words[i : i + shingle_size])
        for i in range(len(words) - shingle_size + 1)
    }
    m = MinHash(num_perm=num_perm)
    for shingle in shingles:
        m.update(shingle.encode("utf-8"))
    return m


def poetry_line_key(line: str) -> str:
    """Reduce a misra to a comparison key that ignores spacing and diacritics.

    Sources disagree on spaces inside compounds, harakat and punctuation, so
    only the bare letter sequence is compared.
    """
    return _NON_LETTER_RE.sub("", line)


def poetry_line_keys(text: str, min_words: int) -> list[str]:
    """Return the keys of all lines with at least ``min_words`` words."""
    keys = []
    for line in text.split("\n"):
        if len(line.split()) >= min_words:
            key = poetry_line_key(line)
            if key:
                keys.append(key)
    return keys


class SourceDedupStats:
    """Per-source dedup counters."""

    def __init__(self) -> None:
        self.input = 0
        self.kept = 0
        self.exact_dupes = 0
        self.line_dupes = 0
        self.near_dupes = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "input": self.input,
            "kept": self.kept,
            "exact_dupes": self.exact_dupes,
            "line_dupes": self.line_dupes,
            "near_dupes": self.near_dupes,
        }


def dedup_split(
    split_dir: Path,
    out_dir: Path,
    cfg: PipelineConfig,
    max_records: int | None,
) -> dict[str, dict[str, int]]:
    """Deduplicate one split globally and write per-source survivors."""
    near = cfg.dedup.near
    lines_cfg = cfg.dedup.poetry_lines
    use_lines = lines_cfg.enabled and split_dir.name == POETRY
    seen: set[bytes] = set()
    seen_lines: set[str] = set()
    lsh = (
        MinHashLSH(threshold=near.jaccard_threshold, num_perm=near.num_perm)
        if near.enabled
        else None
    )
    next_id = 0
    stats: dict[str, SourceDedupStats] = {}

    for path in _ordered_sources(split_dir):
        source = _source_from_path(path)
        source_stats = SourceDedupStats()
        source_lsh = None if source in near.skip_sources else lsh
        out_path = out_dir / split_dir.name / f"{source}.jsonl.gz"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with gzip.open(out_path, "wt", encoding="utf-8") as out:
            for record in tqdm(read_jsonl(path), desc=f"dedup {source}", unit="rec"):
                if max_records is not None and source_stats.input >= max_records:
                    break
                source_stats.input += 1
                text = record["text"]

                if cfg.dedup.exact:
                    digest = _text_digest(text)
                    if digest in seen:
                        source_stats.exact_dupes += 1
                        continue
                    seen.add(digest)

                keys: list[str] = []
                if use_lines:
                    keys = poetry_line_keys(text, lines_cfg.min_words)
                    if keys:
                        hits = sum(1 for k in keys if k in seen_lines)
                        if hits / len(keys) >= lines_cfg.max_seen_frac:
                            source_stats.line_dupes += 1
                            continue

                if source_lsh is not None:
                    m = _minhash(text, near.num_perm, near.shingle_size)
                    if m is not None:
                        if lsh.query(m):
                            source_stats.near_dupes += 1
                            continue
                        lsh.insert(str(next_id), m)
                        next_id += 1

                seen_lines.update(keys)
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                source_stats.kept += 1
        stats[source] = source_stats

    return {source: s.to_dict() for source, s in stats.items()}


def dedup(clean_dir: Path, out_dir: Path, cfg: PipelineConfig, max_records: int | None) -> dict[str, object]:
    """Run dedup over every split present under ``clean_dir``."""
    report_splits: dict[str, object] = {}
    for split in (GENERAL, POETRY):
        split_dir = clean_dir / split
        if not split_dir.exists():
            continue
        sources = dedup_split(split_dir, out_dir, cfg, max_records)
        report_splits[split] = {
            "sources": sources,
            "input": sum(s["input"] for s in sources.values()),
            "kept": sum(s["kept"] for s in sources.values()),
        }

    return {
        "stage": "dedup",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "near": {
            "enabled": cfg.dedup.near.enabled,
            "jaccard_threshold": cfg.dedup.near.jaccard_threshold,
            "num_perm": cfg.dedup.near.num_perm,
            "shingle_size": cfg.dedup.near.shingle_size,
            "keep": cfg.dedup.near.keep,
        },
        "poetry_lines": {
            "enabled": cfg.dedup.poetry_lines.enabled,
            "min_words": cfg.dedup.poetry_lines.min_words,
            "max_seen_frac": cfg.dedup.poetry_lines.max_seen_frac,
        },
        "splits": report_splits,
    }


def render_markdown(report: dict[str, object]) -> str:
    """Render the dedup report as Markdown."""
    lines = ["# Dedup stage report", ""]
    lines.append(f"- Generated: {report['created_at']}")
    near = report["near"]  # type: ignore[index]
    lines.append(
        f"- Near-dup: enabled={near['enabled']}, jaccard={near['jaccard_threshold']}, "
        f"num_perm={near['num_perm']}, shingles={near['shingle_size']}, keep={near['keep']}"
    )
    pl = report["poetry_lines"]  # type: ignore[index]
    lines.append(
        f"- Poetry line dedup: enabled={pl['enabled']}, min_words={pl['min_words']}, "
        f"max_seen_frac={pl['max_seen_frac']}"
    )
    lines.append("")
    for split, data in report["splits"].items():  # type: ignore[union-attr]
        lines.append(f"## {split}")
        lines.append("")
        rows = []
        for source, s in data["sources"].items():  # type: ignore[index]
            removed = s["exact_dupes"] + s["line_dupes"] + s["near_dupes"]
            pct = (removed / s["input"] * 100) if s["input"] else 0.0
            rows.append([
                source, s["input"], s["kept"], s["exact_dupes"], s["line_dupes"],
                s["near_dupes"], f"{pct:.1f}%",
            ])
        lines.append(
            md_table(
                ["Source", "Input", "Kept", "Exact dupes", "Line dupes", "Near dupes", "Removed %"],
                rows,
            )
        )
        lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--clean-dir", type=Path, default=CLEAN_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEDUP_DIR)
    parser.add_argument(
        "--max-records",
        type=int,
        default=None,
        help="Per-source input cap for quick smoke tests.",
    )
    return parser.parse_args()


def main() -> None:
    """Run dedup and write reports."""
    args = parse_args()
    cfg = load_config(args.config)
    report = dedup(args.clean_dir, args.out_dir, cfg, args.max_records)
    save_report(args.out_dir / "dedup_report", report, render_markdown(report))
    total_kept = sum(s["kept"] for s in report["splits"].values())  # type: ignore[misc]
    total_in = sum(s["input"] for s in report["splits"].values())  # type: ignore[misc]
    print(f"Deduplicated {total_kept:,}/{total_in:,} records into {args.out_dir}")


if __name__ == "__main__":
    main()
