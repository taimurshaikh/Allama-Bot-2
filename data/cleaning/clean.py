"""Stage A: normalize and quality-filter the raw corpus.

Streams each raw source through Urdu-aware normalization and the quality
filters, writing survivors to ``data/clean/<split>/<source>.jsonl.gz`` and an
auditable drop-reason report. Sources with ``policy: drop`` are skipped
entirely; everything else is cleaned in place (token caps come later in blend).

Usage::

    python data/cleaning/clean.py
    python data/cleaning/clean.py --max-records 5000          # smoke test
    python data/cleaning/clean.py --config path/to/config.yaml
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import GENERAL, POETRY, read_jsonl
from config import PipelineConfig, load_config
from filters import PASS, check_document
from normalize_text import normalize_document, resolve_strip_diacritics
from report import md_table, save_report

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional.
    def tqdm(iterable, **_kwargs):  # type: ignore[misc]
        return iterable

DATA_DIR = Path(__file__).resolve().parents[1]
RAW_UR_DIR = DATA_DIR / "raw" / "ur"
RAW_POETRY_DIR = DATA_DIR / "raw" / "poetry"
CLEAN_DIR = DATA_DIR / "clean"


def _source_from_path(path: Path) -> str:
    """Derive a source id from a JSONL filename stem."""
    name = path.name
    for suffix in (".jsonl.gz", ".jsonl"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def _jsonl_paths(raw_dir: Path) -> list[Path]:
    """Return sorted JSONL/JSONL.GZ paths in a raw directory."""
    return sorted(p for p in raw_dir.glob("*.jsonl*") if p.suffix in {".jsonl", ".gz"})


class SourceCleanStats:
    """Per-source counters for the clean stage."""

    def __init__(self) -> None:
        self.input = 0
        self.kept = 0
        self.drop_reasons: Counter[str] = Counter()

    @property
    def dropped(self) -> int:
        return self.input - self.kept

    def to_dict(self) -> dict[str, object]:
        return {
            "input": self.input,
            "kept": self.kept,
            "dropped": self.dropped,
            "drop_reasons": dict(self.drop_reasons.most_common()),
        }


def clean_source(
    path: Path,
    source: str,
    split: str,
    cfg: PipelineConfig,
    out_dir: Path,
    max_records: int | None,
) -> SourceCleanStats:
    """Clean one source file and write survivors to ``out_dir/<split>/``."""
    policy = cfg.policy_for(source)
    lang = policy.lang
    filters = cfg.poetry_filters if split == POETRY else cfg.filters_for(source)
    strip_diac = resolve_strip_diacritics(cfg.normalize.strip_diacritics, split)

    out_path = out_dir / split / f"{source}.jsonl.gz"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stats = SourceCleanStats()
    with gzip.open(out_path, "wt", encoding="utf-8") as out:
        for record in tqdm(read_jsonl(path), desc=f"clean {source}", unit="rec"):
            if max_records is not None and stats.input >= max_records:
                break
            stats.input += 1
            text = normalize_document(
                record["text"],
                cfg.normalize,
                lang=lang,
                strip_diacritics=strip_diac,
            )
            reason = check_document(text, filters, lang=lang)
            if reason != PASS:
                stats.drop_reasons[reason] += 1
                continue
            record["text"] = text
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            stats.kept += 1
    return stats


def clean(
    raw_ur_dir: Path,
    raw_poetry_dir: Path,
    out_dir: Path,
    cfg: PipelineConfig,
    max_records: int | None,
) -> dict[str, object]:
    """Run the clean stage over both splits and return the report."""
    splits = {
        GENERAL: (raw_ur_dir, []),
        POETRY: (raw_poetry_dir, []),
    }
    report_splits: dict[str, object] = {}
    dropped_sources: list[str] = []

    for split, (raw_dir, _) in splits.items():
        if not raw_dir.exists():
            continue
        source_stats: dict[str, dict[str, object]] = {}
        for path in _jsonl_paths(raw_dir):
            source = _source_from_path(path)
            if cfg.policy_for(source).dropped:
                dropped_sources.append(source)
                continue
            stats = clean_source(path, source, split, cfg, out_dir, max_records)
            source_stats[source] = stats.to_dict()
        report_splits[split] = {
            "sources": source_stats,
            "input": sum(s["input"] for s in source_stats.values()),  # type: ignore[misc]
            "kept": sum(s["kept"] for s in source_stats.values()),  # type: ignore[misc]
        }

    return {
        "stage": "clean",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dropped_sources": dropped_sources,
        "splits": report_splits,
    }


def render_markdown(report: dict[str, object]) -> str:
    """Render the clean report as Markdown."""
    lines = ["# Clean stage report", ""]
    lines.append(f"- Generated: {report['created_at']}")
    lines.append(f"- Dropped sources: {', '.join(report['dropped_sources']) or 'none'}")
    lines.append("")
    for split, data in report["splits"].items():  # type: ignore[union-attr]
        lines.append(f"## {split}")
        lines.append("")
        rows = []
        for source, s in data["sources"].items():  # type: ignore[index]
            drop_pct = (s["dropped"] / s["input"] * 100) if s["input"] else 0.0
            reasons = ", ".join(f"{k}={v:,}" for k, v in s["drop_reasons"].items())
            rows.append([source, s["input"], s["kept"], s["dropped"], f"{drop_pct:.1f}%", reasons or "-"])
        lines.append(
            md_table(["Source", "Input", "Kept", "Dropped", "Drop %", "Reasons"], rows)
        )
        lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--raw-ur-dir", type=Path, default=RAW_UR_DIR)
    parser.add_argument("--raw-poetry-dir", type=Path, default=RAW_POETRY_DIR)
    parser.add_argument("--out-dir", type=Path, default=CLEAN_DIR)
    parser.add_argument(
        "--max-records",
        type=int,
        default=None,
        help="Per-source input cap for quick smoke tests.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the clean stage and write reports."""
    args = parse_args()
    cfg = load_config(args.config)
    report = clean(args.raw_ur_dir, args.raw_poetry_dir, args.out_dir, cfg, args.max_records)
    save_report(args.out_dir / "clean_report", report, render_markdown(report))
    total_kept = sum(s["kept"] for s in report["splits"].values())  # type: ignore[misc]
    total_in = sum(s["input"] for s in report["splits"].values())  # type: ignore[misc]
    print(f"Cleaned {total_kept:,}/{total_in:,} records into {args.out_dir}")


if __name__ == "__main__":
    main()
