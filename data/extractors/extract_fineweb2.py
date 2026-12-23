"""Extract FineWeb-2 Urdu (``urd_Arab``) into the unified JSONL schema.

Source: https://huggingface.co/datasets/HuggingFaceFW/fineweb-2 (ODC-By),
config ``urd_Arab``: ~4.8M web documents, already language-identified,
quality-filtered and MinHash-deduplicated by Hugging Face. It replaces the
CC-100 / Leipzig / UFAL web pool, whose local copies were lost.

Download (6.9 GB)::

    python -c "from huggingface_hub import snapshot_download as s; \
        s('HuggingFaceFW/fineweb-2', repo_type='dataset', \
          allow_patterns='data/urd_Arab/*', local_dir='data/files/fineweb2')"

Each document becomes one record; paragraph breaks are kept as newlines (the
poetry miner needs line structure). The record also carries ``url`` for
provenance and domain-level analysis. The ``test`` split is written separately
(``fineweb2_test``) and is not part of the training pool.
"""

import sys
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import GENERAL, has_urdu, write_jsonl

DATA_DIR = Path(__file__).resolve().parents[1]
INPUT_DIR = DATA_DIR / "files" / "fineweb2" / "data" / "urd_Arab"
OUTPUT_DIR = DATA_DIR / "raw" / "ur"


def iter_documents(paths: list[Path], source: str) -> Iterator[dict[str, str]]:
    """Stream documents from FineWeb-2 parquet files."""
    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=10_000, columns=["text", "url"]):
            for text, url in zip(batch.column("text").to_pylist(), batch.column("url").to_pylist()):
                lines = [" ".join(line.split()) for line in (text or "").split("\n")]
                text = "\n".join(line for line in lines if line)
                if text and has_urdu(text):
                    yield {"source": source, "text": text, "category": GENERAL, "url": url or ""}


def main() -> None:
    """Write ``fineweb2.jsonl.gz`` (train) and ``fineweb2_test.jsonl.gz`` to ``data/raw/ur/``."""
    for split, source in (("train", "fineweb2"), ("test", "fineweb2_test")):
        paths = sorted((INPUT_DIR / split).glob("*.parquet"))
        out = OUTPUT_DIR / f"{source}.jsonl.gz"
        print(f"Wrote {write_jsonl(out, iter_documents(paths, source))} records to {out}")


if __name__ == "__main__":
    main()
