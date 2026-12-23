"""Mine Urdu verse out of FineWeb-2 web documents.

FineWeb-2 Urdu is mostly news and blogs, but forum posts, columns and poetry
sites quote ghazals and nazms. This finds runs of lines that look like verse:

- every line has ``MIN_WORDS``..``MAX_WORDS`` words and does not end in a full
  stop (verse lines almost never do);
- adjacent line lengths are similar (within ``LEN_RATIO`` in characters);
- the run has at least ``MIN_LINES`` lines (two couplets);
- rhyme: in at least ``RHYME_FRAC`` of the couplets, the second line shares its
  last word (radif) or its last two letters (qafiya) with the run's most common
  couplet ending. This separates ghazal-like text from lists and headlines.

Each run becomes one poetry record (``form: "unknown"``). The poetry quality
gate and the misra-level dedup against Rekhta run downstream as usual.

Usage::

    python data/poetry/mine_fineweb2_verse.py
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Iterator

_DATA_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_DATA_ROOT))

from common import write_jsonl

INPUT_PATH = _DATA_ROOT / "raw" / "ur" / "fineweb2.jsonl.gz"
OUTPUT_PATH = _DATA_ROOT / "raw" / "poetry" / "fineweb2_verse.jsonl"

MIN_WORDS = 4
MAX_WORDS = 16
MIN_LINES = 4
LEN_RATIO = 1.8
RHYME_FRAC = 0.6
_LETTERS_RE = re.compile(r"[^\u0621-\u063a\u0641-\u064a\u0671-\u06d3 ]")
_STOPS = ("\u06d4", ".", ":", "!", "\u061f", "?")


def _is_verse_line(line: str) -> bool:
    n = len(line.split())
    return MIN_WORDS <= n <= MAX_WORDS and not line.rstrip().endswith(_STOPS)


def _ending(line: str) -> tuple[str, str]:
    """(last word, last two letters) of a line, letters only."""
    words = _LETTERS_RE.sub("", line).split()
    last = words[-1] if words else ""
    return last, last[-2:]


def rhymes(lines: list[str]) -> bool:
    """True when most couplets end on a shared radif or qafiya."""
    seconds = [_ending(lines[i]) for i in range(1, len(lines), 2)]
    if len(seconds) < 2:
        return False
    for idx in (0, 1):
        common, count = Counter(e[idx] for e in seconds if e[idx]).most_common(1)[0] if any(e[idx] for e in seconds) else ("", 0)
        if common and count / len(seconds) >= RHYME_FRAC:
            return True
    return False


def verse_runs(text: str) -> Iterator[list[str]]:
    """Yield runs of consecutive verse-like lines that rhyme."""
    run: list[str] = []

    def flush() -> Iterator[list[str]]:
        if len(run) >= MIN_LINES:
            lines = run[: len(run) - len(run) % 2]  # whole couplets only
            if rhymes(lines):
                yield list(lines)

    for raw in text.split("\n"):
        line = raw.strip()
        if _is_verse_line(line) and (
            not run or max(len(line), len(run[-1])) <= LEN_RATIO * min(len(line), len(run[-1]))
        ):
            run.append(line)
            continue
        yield from flush()
        run = [line] if _is_verse_line(line) else []
    yield from flush()


def iter_records(path: Path) -> Iterator[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            domain = doc.get("url", "").split("/")[2] if "//" in doc.get("url", "") else ""
            for lines in verse_runs(doc["text"]):
                yield {"poet": domain, "form": "unknown", "text": "\n".join(lines)}


def main() -> None:
    count = write_jsonl(OUTPUT_PATH, iter_records(INPUT_PATH))
    print(f"Wrote {count} records to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
