"""Mine Urdu verse out of FineWeb-2 web documents.

FineWeb-2 Urdu is mostly news and blogs, but forum posts, columns and poetry
sites quote ghazals and nazms. This finds runs of lines that look like verse:

- every line has ``MIN_WORDS``..``MAX_WORDS`` words and does not end in a full
  stop (verse lines almost never do);
- adjacent line lengths are similar (within ``LEN_RATIO`` in characters);
- the run has at least ``MIN_LINES`` lines (two couplets);
- no digits, list bullets or ellipses (lists, tables and headline feeds);
- metre proxy: line lengths in characters vary little (coefficient of
  variation <= ``MAX_LEN_CV``); verse in one metre has near-equal lines,
  headline lists do not;
- rhyme: in at least ``RHYME_FRAC`` of the couplets the second line ends in the
  run's most common last word (radif), or in at least ``QAFIYA_FRAC`` of them
  it ends in the same last two letters (qafiya).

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
QAFIYA_FRAC = 0.8
MAX_LEN_CV = 0.15
_BAD_RE = re.compile(r"[0-9\u0660-\u0669\u06f0-\u06f9%\u2026\u2022|•]|^[-*–—]|\.\.\.")
_LETTERS_RE = re.compile(r"[^\u0621-\u063a\u0641-\u064a\u0671-\u06d3 ]")
_STOPS = ("\u06d4", ".", ":", "!", "\u061f", "?")


def _is_verse_line(line: str) -> bool:
    n = len(line.split())
    return (
        MIN_WORDS <= n <= MAX_WORDS
        and not line.rstrip().endswith(_STOPS)
        and not _BAD_RE.search(line)
    )


def _uniform_lengths(lines: list[str]) -> bool:
    lengths = [len(line) for line in lines]
    mean = sum(lengths) / len(lengths)
    var = sum((n - mean) ** 2 for n in lengths) / len(lengths)
    return mean > 0 and (var**0.5) / mean <= MAX_LEN_CV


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
    for idx, need in ((0, RHYME_FRAC), (1, QAFIYA_FRAC)):
        counts = Counter(e[idx] for e in seconds if e[idx])
        if counts and counts.most_common(1)[0][1] / len(seconds) >= need:
            return True
    return False


def verse_runs(text: str) -> Iterator[list[str]]:
    """Yield runs of consecutive verse-like lines that rhyme."""
    run: list[str] = []

    def flush() -> Iterator[list[str]]:
        if len(run) >= MIN_LINES:
            lines = run[: len(run) - len(run) % 2]  # whole couplets only
            if _uniform_lengths(lines) and rhymes(lines):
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
