"""Package the raw JSONL corpus into sharded train datasets.

Reads ``data/raw/ur/*.jsonl`` (general schema) and ``data/raw/poetry/*.jsonl``
(poetry schema), routes records into ``general`` and ``poetry`` datasets,
removes exact duplicate texts, and writes gzipped JSONL shards plus a per-dataset
``manifest.json``. Token statistics use the Llama 3.1 tokenizer.

Usage::

    python data/package_dataset.py
    python data/package_dataset.py --records-per-shard 50000 --max-records 10000
    python data/package_dataset.py --no-dedup

Llama 3.1 is a gated model: run ``huggingface-cli login`` and accept the license
once before using this script.
"""

import argparse
import gzip
import hashlib
import json
import os
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import GENERAL, POETRY, read_jsonl

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional; fall back to a no-op.
    def tqdm(iterable, **_kwargs):  # type: ignore[misc]
        return iterable

RAW_UR_DIR = Path(__file__).resolve().parent / "raw" / "ur"
RAW_POETRY_DIR = Path(__file__).resolve().parent / "raw" / "poetry"
DIST_DIR = Path(__file__).resolve().parent / "dist"
# Override with an ungated mirror of the identical tokenizer when no HF token is
# available, e.g. ALLAMA_TOKENIZER=unsloth/Meta-Llama-3.1-8B.
TOKENIZER_NAME = os.environ.get("ALLAMA_TOKENIZER", "meta-llama/Llama-3.1-8B")
GENERAL_SCHEMA = {"source": "str", "text": "str", "category": "str"}
POETRY_SCHEMA = {"poet": "str", "form": "str", "text": "str"}
SPLIT_SCHEMAS = {GENERAL: GENERAL_SCHEMA, POETRY: POETRY_SCHEMA}
TOKENIZE_BATCH = 1000


@dataclass(frozen=True)
class PackRecord:
    """Internal record for packaging: payload to write, source id, split, text."""

    payload: dict[str, str]
    source: str
    split: str
    text: str

# Maps each raw source id to a human-friendly category for token roll-ups.
# Edit this as sources are added. Unmapped general sources fall back to "Other";
# every poetry-split source is always grouped under "Poetry".
SOURCE_GROUPS: dict[str, str] = {
    "wikipedia": "Wikipedia",
    "leipzig_wikipedia": "Wikipedia",
    "makhzan": "Makhzan",
    "leipzig_newscrawl": "News",
    "leipzig_web": "Web",
    "cc100": "Web",
    "ufal": "Web",
}


def group_for(source: str, split: str) -> str:
    """Map a (source, split) pair to its display category."""
    if split == POETRY:
        return "Poetry"
    return SOURCE_GROUPS.get(source, "Other")


def load_tokenizer():
    """Load the Llama 3.1 fast tokenizer, with a clear error if it is gated."""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "transformers is required. Install it with: pip install -r requirements.txt"
        ) from exc

    try:
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    except Exception as exc:  # noqa: BLE001 - surface a friendly hint for any auth/network error
        raise SystemExit(
            f"Could not load '{TOKENIZER_NAME}'. It is a gated model.\n"
            "Run `huggingface-cli login` and accept the license at "
            "https://huggingface.co/meta-llama/Llama-3.1-8B, then retry.\n"
            f"Underlying error: {exc}"
        ) from exc

    # Avoid noisy "sequence longer than model_max_length" warnings; we only count.
    tokenizer.model_max_length = int(1e12)
    return tokenizer


def text_hash(text: str) -> bytes:
    """Return a compact digest for exact-text dedup (small to keep memory low)."""
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def split_for(category: str) -> str:
    """Map a record category to its output split."""
    return POETRY if category == POETRY else GENERAL


class ShardWriter:
    """Writes records to gzipped JSONL shards of a fixed record count."""

    def __init__(self, split: str, out_dir: Path, records_per_shard: int) -> None:
        self.split = split
        self.out_dir = out_dir
        self.shard_dir = out_dir / "shards"
        self.records_per_shard = records_per_shard
        self.part_paths: list[Path] = []
        self._fh: gzip.GzipFile | None = None
        self._in_shard = 0
        self.total_records = 0

    def _open_new(self) -> None:
        if self._fh is not None:
            self._fh.close()
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        idx = len(self.part_paths)
        path = self.shard_dir / f"{self.split}-{idx:05d}.part.jsonl.gz"
        self.part_paths.append(path)
        self._fh = gzip.open(path, "wt", encoding="utf-8")
        self._in_shard = 0

    def write(self, record: dict[str, str]) -> None:
        """Append one record, rolling over to a new shard when full."""
        if self._fh is None or self._in_shard >= self.records_per_shard:
            self._open_new()
        assert self._fh is not None
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._in_shard += 1
        self.total_records += 1

    def close(self) -> None:
        """Flush the final shard."""
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def finalize(self) -> list[dict[str, object]]:
        """Rename parts to ``<split>-NNNNN-of-MMMMM`` and describe each shard."""
        self.close()
        total = len(self.part_paths)
        shards: list[dict[str, object]] = []
        for idx, part in enumerate(self.part_paths):
            final = self.shard_dir / f"{self.split}-{idx:05d}-of-{total:05d}.jsonl.gz"
            part.rename(final)
            shards.append(
                {
                    "path": str(final.relative_to(self.out_dir)),
                    "num_records": _count_lines(final),
                    "num_bytes": final.stat().st_size,
                    "sha256": _sha256(final),
                }
            )
        return shards


def _sha256(path: Path) -> str:
    """Compute the SHA-256 of a file in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _count_lines(path: Path) -> int:
    """Count newline-terminated records in a gzipped shard."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return sum(1 for _ in f)


class SourceStats:
    """Accumulates per-source counts and a tokens-per-document histogram."""

    def __init__(self) -> None:
        self.num_records = 0
        self.num_tokens = 0
        self.duplicates_removed = 0
        self.tokens_per_doc: Counter[int] = Counter()

    def add(self, n_tokens: int) -> None:
        self.num_records += 1
        self.num_tokens += n_tokens
        self.tokens_per_doc[n_tokens] += 1


def percentile_from_hist(hist: Counter[int], pct: float) -> int:
    """Nearest-rank percentile from a value -> frequency histogram."""
    total = sum(hist.values())
    if total == 0:
        return 0
    rank = max(1, math.ceil(pct / 100 * total))
    cumulative = 0
    for value in sorted(hist):
        cumulative += hist[value]
        if cumulative >= rank:
            return value
    return max(hist)


def summarize_hist(hist: Counter[int]) -> dict[str, float]:
    """Summary statistics for a tokens-per-document histogram."""
    total = sum(hist.values())
    if total == 0:
        return {"count": 0, "mean": 0.0, "median": 0, "p90": 0, "min": 0, "max": 0}
    num_tokens = sum(value * freq for value, freq in hist.items())
    return {
        "count": total,
        "mean": round(num_tokens / total, 2),
        "median": percentile_from_hist(hist, 50),
        "p90": percentile_from_hist(hist, 90),
        "min": min(hist),
        "max": max(hist),
    }


def _jsonl_paths(raw_dir: Path) -> list[Path]:
    """Return sorted JSONL/JSONL.GZ paths in a raw directory."""
    return sorted(p for p in raw_dir.glob("*.jsonl*") if p.suffix in {".jsonl", ".gz"})


def _source_from_path(path: Path) -> str:
    """Derive a source id from a JSONL filename stem."""
    name = path.name
    if name.endswith(".jsonl.gz"):
        return name[: -len(".jsonl.gz")]
    if name.endswith(".jsonl"):
        return name[: -len(".jsonl")]
    return path.stem


def iter_pack_records(
    raw_ur_dir: Path,
    raw_poetry_dir: Path,
    max_records: int | None,
) -> Iterator[PackRecord]:
    """Yield normalized packaging records from general and poetry raw dirs."""
    yielded = 0

    if raw_ur_dir.exists():
        for path in _jsonl_paths(raw_ur_dir):
            for record in read_jsonl(path):
                yield PackRecord(
                    payload=record,
                    source=record["source"],
                    split=split_for(record.get("category", GENERAL)),
                    text=record["text"],
                )
                yielded += 1
                if max_records is not None and yielded >= max_records:
                    return

    if raw_poetry_dir.exists():
        for path in _jsonl_paths(raw_poetry_dir):
            source = _source_from_path(path)
            for record in read_jsonl(path):
                yield PackRecord(
                    payload=record,
                    source=source,
                    split=POETRY,
                    text=record["text"],
                )
                yielded += 1
                if max_records is not None and yielded >= max_records:
                    return


def package(
    raw_ur_dir: Path,
    raw_poetry_dir: Path,
    dist_dir: Path,
    records_per_shard: int,
    dedup: bool,
    max_records: int | None,
) -> dict[str, object]:
    """Run the full packaging pass and return the aggregated stats report."""
    if not raw_ur_dir.exists() and not raw_poetry_dir.exists():
        raise SystemExit(
            "No raw corpus found. Run extractors/downloaders first "
            f"(expected {raw_ur_dir} and/or {raw_poetry_dir})."
        )

    tokenizer = load_tokenizer()

    writers = {
        GENERAL: ShardWriter(GENERAL, dist_dir / GENERAL, records_per_shard),
        POETRY: ShardWriter(POETRY, dist_dir / POETRY, records_per_shard),
    }
    stats: dict[str, dict[str, SourceStats]] = {
        GENERAL: defaultdict(SourceStats),
        POETRY: defaultdict(SourceStats),
    }
    seen: set[bytes] = set()
    duplicates: dict[str, int] = defaultdict(int)

    batch: list[PackRecord] = []

    def flush_batch() -> None:
        if not batch:
            return
        encodings = tokenizer([r.text for r in batch], add_special_tokens=False)
        for pack, ids in zip(batch, encodings["input_ids"]):
            writers[pack.split].write(pack.payload)
            stats[pack.split][pack.source].add(len(ids))
        batch.clear()

    for pack in tqdm(
        iter_pack_records(raw_ur_dir, raw_poetry_dir, max_records),
        desc="packaging",
        unit="rec",
    ):
        if dedup:
            digest = text_hash(pack.text)
            if digest in seen:
                duplicates[pack.source] += 1
                continue
            seen.add(digest)
        batch.append(pack)
        if len(batch) >= TOKENIZE_BATCH:
            flush_batch()
    flush_batch()

    report = _finalize(dist_dir, writers, stats, duplicates, records_per_shard, dedup)
    return report


def _finalize(
    dist_dir: Path,
    writers: dict[str, ShardWriter],
    stats: dict[str, dict[str, SourceStats]],
    duplicates: dict[str, int],
    records_per_shard: int,
    dedup: bool,
) -> dict[str, object]:
    """Write per-split manifests and assemble the overall stats report."""
    created_at = datetime.now(timezone.utc).isoformat()
    splits_report: dict[str, object] = {}

    for split, writer in writers.items():
        shards = writer.finalize()
        source_stats = stats[split]
        for source in source_stats:
            source_stats[source].duplicates_removed = duplicates.get(source, 0)

        split_hist: Counter[int] = Counter()
        for src in source_stats.values():
            split_hist.update(src.tokens_per_doc)

        num_records = sum(s.num_records for s in source_stats.values())
        num_tokens = sum(s.num_tokens for s in source_stats.values())

        sources_payload = {
            source: {
                "num_records": s.num_records,
                "num_tokens": s.num_tokens,
                "duplicates_removed": s.duplicates_removed,
                "tokens_per_doc": summarize_hist(s.tokens_per_doc),
            }
            for source, s in sorted(source_stats.items())
        }

        manifest = {
            "dataset": split,
            "schema": SPLIT_SCHEMAS[split],
            "tokenizer": TOKENIZER_NAME,
            "created_at": created_at,
            "dedup": dedup,
            "records_per_shard": records_per_shard,
            "num_shards": len(shards),
            "num_records": num_records,
            "num_tokens": num_tokens,
            "num_unique_documents": num_records,
            "tokens_per_doc": summarize_hist(split_hist),
            "sources": sources_payload,
            "shards": shards,
        }

        manifest_path = dist_dir / split / "manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        splits_report[split] = manifest

    return {
        "created_at": created_at,
        "tokenizer": TOKENIZER_NAME,
        "total_tokens": sum(s["num_tokens"] for s in splits_report.values()),  # type: ignore[index]
        "total_records": sum(s["num_records"] for s in splits_report.values()),  # type: ignore[index]
        "total_duplicates_removed": sum(duplicates.values()),
        "groups": _group_totals(splits_report),
        "splits": splits_report,
    }


def _group_totals(splits_report: dict[str, object]) -> dict[str, dict[str, object]]:
    """Roll source-level tokens/records up into display categories."""
    groups: dict[str, dict[str, object]] = {}
    for split, manifest in splits_report.items():
        for source, s in manifest["sources"].items():  # type: ignore[index]
            group = group_for(source, split)
            bucket = groups.setdefault(
                group, {"num_tokens": 0, "num_records": 0, "sources": []}
            )
            bucket["num_tokens"] += s["num_tokens"]  # type: ignore[operator]
            bucket["num_records"] += s["num_records"]  # type: ignore[operator]
            bucket["sources"].append(source)  # type: ignore[union-attr]
    return groups


def write_stats(report: dict[str, object], dist_dir: Path) -> None:
    """Write the machine-readable and human-readable stats reports."""
    dist_dir.mkdir(parents=True, exist_ok=True)
    (dist_dir / "stats.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (dist_dir / "stats.md").write_text(_render_markdown(report), encoding="utf-8")


def _render_markdown(report: dict[str, object]) -> str:
    """Render the stats report as a readable Markdown document."""
    lines: list[str] = ["# Corpus statistics", ""]
    lines.append(f"- Generated: {report['created_at']}")
    lines.append(f"- Tokenizer: `{report['tokenizer']}`")
    lines.append(f"- Total Urdu tokens: {report['total_tokens']:,}")
    lines.append(f"- Total documents: {report['total_records']:,}")
    lines.append(f"- Duplicates removed: {report['total_duplicates_removed']:,}")
    lines.append("")

    lines.append("## Tokens by category")
    lines.append("")
    lines.append("| Category | Tokens | Documents |")
    lines.append("| --- | ---: | ---: |")
    groups = report["groups"]  # type: ignore[index]
    for group, g in sorted(groups.items(), key=lambda kv: kv[1]["num_tokens"], reverse=True):
        lines.append(f"| {group} | {g['num_tokens']:,} | {g['num_records']:,} |")
    lines.append(
        f"| **Total** | {report['total_tokens']:,} | {report['total_records']:,} |"
    )
    lines.append("")

    lines.append("## Poetry vs non-poetry")
    lines.append("")
    lines.append("| Split | Documents | Tokens | Shards |")
    lines.append("| --- | ---: | ---: | ---: |")
    splits = report["splits"]  # type: ignore[index]
    for split, manifest in splits.items():  # type: ignore[union-attr]
        lines.append(
            f"| {split} | {manifest['num_records']:,} | "
            f"{manifest['num_tokens']:,} | {manifest['num_shards']} |"
        )
    lines.append("")

    for split, manifest in splits.items():  # type: ignore[union-attr]
        lines.append(f"## {split}")
        lines.append("")
        tpd = manifest["tokens_per_doc"]
        lines.append(
            f"Tokens per document - mean {tpd['mean']}, median {tpd['median']}, "
            f"p90 {tpd['p90']}, min {tpd['min']}, max {tpd['max']}."
        )
        lines.append("")
        lines.append("| Source | Documents | Tokens | Dupes removed | Mean tok/doc | Median | p90 |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for source, s in manifest["sources"].items():
            st = s["tokens_per_doc"]
            lines.append(
                f"| {source} | {s['num_records']:,} | {s['num_tokens']:,} | "
                f"{s['duplicates_removed']:,} | {st['mean']} | {st['median']} | {st['p90']} |"
            )
        lines.append("")

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-ur-dir", type=Path, default=RAW_UR_DIR)
    parser.add_argument("--raw-poetry-dir", type=Path, default=RAW_POETRY_DIR)
    parser.add_argument("--dist-dir", type=Path, default=DIST_DIR)
    parser.add_argument("--records-per-shard", type=int, default=100_000)
    parser.add_argument("--max-records", type=int, default=None, help="Cap for quick test runs.")
    parser.add_argument("--no-dedup", dest="dedup", action="store_false")
    parser.set_defaults(dedup=True)
    return parser.parse_args()


def main() -> None:
    """Package the corpus and emit manifests plus statistics."""
    args = parse_args()
    report = package(
        raw_ur_dir=args.raw_ur_dir,
        raw_poetry_dir=args.raw_poetry_dir,
        dist_dir=args.dist_dir,
        records_per_shard=args.records_per_shard,
        dedup=args.dedup,
        max_records=args.max_records,
    )
    write_stats(report, args.dist_dir)
    print(
        f"Packaged {report['total_records']:,} docs / "
        f"{report['total_tokens']:,} tokens into {args.dist_dir}"
    )


if __name__ == "__main__":
    main()
