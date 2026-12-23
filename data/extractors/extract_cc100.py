"""Extract the CC-100 Urdu corpus into the unified JSONL schema.

CC-100 is plain text where a blank line marks a document boundary and the
non-blank lines within a block are that document's paragraphs. Each document
becomes one record, with paragraphs joined by newlines.

The ``.xz`` input is multi-GB uncompressed, so it is streamed line by line and
the gzipped output keeps disk usage down.
"""

import lzma
import sys
from pathlib import Path
from typing import Iterator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import GENERAL, has_urdu, normalize, to_record, write_jsonl

SOURCE = "cc100"
INPUT_PATH = Path(__file__).resolve().parents[1] / "files" / "cc-100.txt.xz"
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "raw" / "ur" / "cc100.jsonl.gz"


def iter_documents(input_path: Path) -> Iterator[dict[str, str]]:
    """Stream documents from CC-100, grouping paragraphs by blank-line breaks."""
    paragraphs: list[str] = []

    def flush() -> Iterator[dict[str, str]]:
        if not paragraphs:
            return
        text = "\n".join(paragraphs)
        paragraphs.clear()
        if has_urdu(text):
            yield to_record(SOURCE, text, GENERAL)

    with lzma.open(input_path, "rt", encoding="utf-8") as f:
        for raw in f:
            paragraph = normalize(raw)
            if paragraph:
                paragraphs.append(paragraph)
            else:
                yield from flush()
        yield from flush()


def main() -> None:
    """Extract CC-100 to ``data/raw/ur/cc100.jsonl.gz``."""
    count = write_jsonl(OUTPUT_PATH, iter_documents(INPUT_PATH))
    print(f"Wrote {count} records to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
