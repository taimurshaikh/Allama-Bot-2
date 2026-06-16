"""Extract the UFAL Urdu monolingual corpus into the unified JSONL schema.

The UFAL dump is gzipped plain text with one sentence per line and no document
boundaries, so each non-empty Urdu line becomes one record.
"""

import gzip
import sys
from pathlib import Path
from typing import Iterator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import GENERAL, has_urdu, normalize, to_record, write_jsonl

SOURCE = "ufal"
INPUT_PATH = Path(__file__).resolve().parents[1] / "files" / "ufal.gz"
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "raw" / "ur" / "ufal.jsonl"


def iter_sentences(input_path: Path) -> Iterator[dict[str, str]]:
    """Stream one record per non-empty Urdu line."""
    with gzip.open(input_path, "rt", encoding="utf-8") as f:
        for raw in f:
            text = normalize(raw)
            if text and has_urdu(text):
                yield to_record(SOURCE, text, GENERAL)


def main() -> None:
    """Extract UFAL to ``data/raw/ur/ufal.jsonl``."""
    count = write_jsonl(OUTPUT_PATH, iter_sentences(INPUT_PATH))
    print(f"Wrote {count} records to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
