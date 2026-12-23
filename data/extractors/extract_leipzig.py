"""Extract Leipzig Corpora archives into the unified JSONL schema.

Leipzig ``*-sentences.txt`` files have one sentence per line, prefixed with a
numeric id and a tab: ``<id>\\t<sentence>``. Each sentence becomes one record.

Handles all three downloaded Leipzig archives:
- urd_newscrawl_2016_1M
- urd-in_web_2015_100K
- urd_wikipedia_2021_300K
"""

import sys
import tarfile
from pathlib import Path
from typing import Iterator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import GENERAL, has_urdu, normalize, to_record, write_jsonl

FILES_DIR = Path(__file__).resolve().parents[1] / "files"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "raw" / "ur"

# archive filename -> (source id, inner archive dir)
ARCHIVES: dict[str, tuple[str, str]] = {
    "leipzig_newscrawl_2016_1M.tar.gz": ("leipzig_newscrawl", "urd_newscrawl_2016_1M"),
    "leipzig_web_2015_100K.tar.gz": ("leipzig_web", "urd-in_web_2015_100K"),
    "urd_wikipedia_2021_300K.tar.gz": ("leipzig_wikipedia", "urd_wikipedia_2021_300K"),
}


def iter_sentences(archive_path: Path, inner_dir: str, source: str) -> Iterator[dict[str, str]]:
    """Stream sentence records from a single Leipzig tar.gz archive."""
    member_name = f"{inner_dir}/{inner_dir}-sentences.txt"
    with tarfile.open(archive_path, "r:gz") as tar:
        member = tar.extractfile(member_name)
        if member is None:
            raise FileNotFoundError(f"{member_name} not found in {archive_path.name}")
        for raw in member:
            line = raw.decode("utf-8").rstrip("\n")
            _, _, sentence = line.partition("\t")
            text = normalize(sentence)
            if text and has_urdu(text):
                yield to_record(source, text, GENERAL)


def extract_archive(filename: str, source: str, inner_dir: str) -> None:
    """Extract one archive to ``data/raw/ur/<source>.jsonl``."""
    archive_path = FILES_DIR / filename
    output_path = OUTPUT_DIR / f"{source}.jsonl"
    count = write_jsonl(output_path, iter_sentences(archive_path, inner_dir, source))
    print(f"Wrote {count} records to {output_path}")


def main() -> None:
    """Extract all configured Leipzig archives."""
    for filename, (source, inner_dir) in ARCHIVES.items():
        extract_archive(filename, source, inner_dir)


if __name__ == "__main__":
    main()
