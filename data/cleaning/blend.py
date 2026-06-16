"""Stage C: blend and downsample to the token budget.

Turns the full deduplicated corpus into a ~150M-token CPT subset:

- English replay gets ``english_fraction`` of the total budget.
- The remaining Urdu budget is split across pools by ``ratios`` (Wikipedia /
  Makhzan / Web), and the Web pool is split across its sources by
  ``web_subcaps`` so CC-100 does not dominate.

Each source is reservoir-sampled (memory-bounded, seeded) and then tokenized in
shuffled order until its token cap is reached, so selection is uniform and
reproducible without loading whole sources into memory. Poetry is copied through
untouched (it is tiny and handled on a separate fine-tuning track).

Usage::

    python data/cleaning/blend.py
    python data/cleaning/blend.py --max-records 5000     # smoke test
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import zlib
from datetime import datetime, timezone
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import GENERAL, POETRY, read_jsonl
from config import PipelineConfig, load_config
from package_dataset import load_tokenizer
from report import md_table, save_report

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional.
    def tqdm(iterable, **_kwargs):  # type: ignore[misc]
        return iterable

DATA_DIR = Path(__file__).resolve().parents[1]
DEDUP_DIR = DATA_DIR / "dedup"
PROCESSED_DIR = DATA_DIR / "processed"
TOKENIZE_BATCH = 1000


def _source_from_path(path: Path) -> str:
    """Derive a source id from a JSONL filename stem."""
    name = path.name
    for suffix in (".jsonl.gz", ".jsonl"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def source_token_caps(cfg: PipelineConfig, sources: list[str]) -> dict[str, int]:
    """Compute the per-source token cap from pool ratios and sub-caps."""
    blend = cfg.blend
    urdu = blend.urdu_tokens
    web_target = round(urdu * blend.ratios.get("web", 0.0))
    caps: dict[str, int] = {}
    for source in sources:
        pool = cfg.policy_for(source).pool
        if pool == "english":
            caps[source] = blend.english_tokens
        elif pool == "web":
            caps[source] = round(web_target * blend.web_subcaps.get(source, 0.0))
        elif pool in blend.ratios:
            caps[source] = round(urdu * blend.ratios[pool])
        else:
            caps[source] = 0
    return caps


def reservoir_sample(records, size: int, rng: Random) -> list[dict]:
    """Uniformly sample up to ``size`` records in a single pass (Algorithm R)."""
    reservoir: list[dict] = []
    for i, record in enumerate(records):
        if i < size:
            reservoir.append(record)
        else:
            j = rng.randint(0, i)
            if j < size:
                reservoir[j] = record
    return reservoir


def fill_to_cap(records: list[dict], cap_tokens: int, tokenizer, out) -> tuple[int, int]:
    """Write records until ``cap_tokens`` is reached. Returns (docs, tokens)."""
    written = 0
    tokens = 0
    batch: list[dict] = []

    def flush() -> None:
        nonlocal written, tokens
        if not batch:
            return
        encodings = tokenizer([r["text"] for r in batch], add_special_tokens=False)
        for record, ids in zip(batch, encodings["input_ids"]):
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
            tokens += len(ids)
        batch.clear()

    for record in records:
        if tokens >= cap_tokens:
            break
        batch.append(record)
        if len(batch) >= TOKENIZE_BATCH:
            flush()
    if tokens < cap_tokens:
        flush()
    return written, tokens


def blend_general(
    dedup_dir: Path,
    out_dir: Path,
    cfg: PipelineConfig,
    tokenizer,
    reservoir_size: int,
) -> dict[str, object]:
    """Blend the general split into the token budget, one source at a time."""
    split_dir = dedup_dir / GENERAL
    paths = sorted(p for p in split_dir.glob("*.jsonl*") if p.suffix in {".jsonl", ".gz"})
    sources = [_source_from_path(p) for p in paths]
    caps = source_token_caps(cfg, sources)

    source_report: dict[str, object] = {}
    for path in paths:
        source = _source_from_path(path)
        cap = caps[source]
        if cap <= 0:
            continue
        rng = Random(cfg.seed ^ zlib.crc32(source.encode("utf-8")))
        sample = reservoir_sample(read_jsonl(path), reservoir_size, rng)
        rng.shuffle(sample)

        out_path = out_dir / GENERAL / f"{source}.jsonl.gz"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(out_path, "wt", encoding="utf-8") as out:
            docs, tokens = fill_to_cap(sample, cap, tokenizer, out)
        source_report[source] = {
            "pool": cfg.policy_for(source).pool,
            "cap_tokens": cap,
            "available_docs": len(sample),
            "docs": docs,
            "tokens": tokens,
        }

    return {
        "sources": source_report,
        "docs": sum(s["docs"] for s in source_report.values()),  # type: ignore[index]
        "tokens": sum(s["tokens"] for s in source_report.values()),  # type: ignore[index]
    }


def copy_poetry(dedup_dir: Path, out_dir: Path, tokenizer) -> dict[str, object]:
    """Copy all deduped poetry through unchanged, recording token counts."""
    split_dir = dedup_dir / POETRY
    if not split_dir.exists():
        return {"sources": {}, "docs": 0, "tokens": 0}

    paths = sorted(p for p in split_dir.glob("*.jsonl*") if p.suffix in {".jsonl", ".gz"})
    source_report: dict[str, object] = {}
    for path in paths:
        source = _source_from_path(path)
        out_path = out_dir / POETRY / f"{source}.jsonl.gz"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        docs = 0
        tokens = 0
        with gzip.open(out_path, "wt", encoding="utf-8") as out:
            batch: list[dict] = []

            def flush() -> None:
                nonlocal docs, tokens
                if not batch:
                    return
                encodings = tokenizer([r["text"] for r in batch], add_special_tokens=False)
                for record, ids in zip(batch, encodings["input_ids"]):
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    docs += 1
                    tokens += len(ids)
                batch.clear()

            for record in read_jsonl(path):
                batch.append(record)
                if len(batch) >= TOKENIZE_BATCH:
                    flush()
            flush()
        source_report[source] = {"docs": docs, "tokens": tokens}

    return {
        "sources": source_report,
        "docs": sum(s["docs"] for s in source_report.values()),  # type: ignore[index]
        "tokens": sum(s["tokens"] for s in source_report.values()),  # type: ignore[index]
    }


def blend(dedup_dir: Path, out_dir: Path, cfg: PipelineConfig, reservoir_size: int) -> dict[str, object]:
    """Run the blend stage and return the report."""
    tokenizer = load_tokenizer()
    general = blend_general(dedup_dir, out_dir, cfg, tokenizer, reservoir_size)
    poetry = copy_poetry(dedup_dir, out_dir, tokenizer)
    return {
        "stage": "blend",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "budget": {
            "target_general_tokens": cfg.blend.target_general_tokens,
            "english_tokens": cfg.blend.english_tokens,
            "urdu_tokens": cfg.blend.urdu_tokens,
        },
        "general": general,
        "poetry": poetry,
    }


def render_markdown(report: dict[str, object]) -> str:
    """Render the blend report as Markdown."""
    budget = report["budget"]  # type: ignore[index]
    lines = ["# Blend stage report", ""]
    lines.append(f"- Generated: {report['created_at']}")
    lines.append(
        f"- Budget: {budget['target_general_tokens']:,} total "
        f"({budget['urdu_tokens']:,} Urdu + {budget['english_tokens']:,} English)"
    )
    lines.append("")

    general = report["general"]  # type: ignore[index]
    lines.append("## general")
    lines.append("")
    rows = []
    for source, s in general["sources"].items():  # type: ignore[index]
        rows.append([source, s["pool"], s["cap_tokens"], s["tokens"], s["docs"]])
    rows.append(["TOTAL", "-", "", general["tokens"], general["docs"]])
    lines.append(md_table(["Source", "Pool", "Cap tokens", "Actual tokens", "Docs"], rows))
    lines.append("")

    poetry = report["poetry"]  # type: ignore[index]
    lines.append("## poetry")
    lines.append("")
    prows = [[src, s["tokens"], s["docs"]] for src, s in poetry["sources"].items()]  # type: ignore[index]
    prows.append(["TOTAL", poetry["tokens"], poetry["docs"]])
    lines.append(md_table(["Source", "Tokens", "Docs"], prows))
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--dedup-dir", type=Path, default=DEDUP_DIR)
    parser.add_argument("--out-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument(
        "--max-records",
        type=int,
        default=None,
        help="Reservoir size override for quick smoke tests.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the blend stage and write reports."""
    args = parse_args()
    cfg = load_config(args.config)
    reservoir_size = args.max_records or cfg.blend.reservoir_per_source
    report = blend(args.dedup_dir, args.out_dir, cfg, reservoir_size)
    save_report(args.out_dir / "blend_report", report, render_markdown(report))
    general = report["general"]  # type: ignore[index]
    print(
        f"Blended {general['tokens']:,} general tokens "
        f"({general['docs']:,} docs) into {args.out_dir}"
    )


if __name__ == "__main__":
    main()
