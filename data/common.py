"""Shared helpers for the unified Urdu corpus schema.

The unified record schema is intentionally tiny::

    {"source": str, "text": str, "category": str}

``category`` is either ``"general"`` or ``"poetry"``. Extraction stays minimal
(strip, drop empty, require Urdu script); heavy cleaning is a downstream stage.
"""

import gzip
import json
import re
from pathlib import Path
from typing import Iterable, Iterator, TextIO

GENERAL = "general"
POETRY = "poetry"

# Arabic script block covers the characters used by Urdu.
_URDU_RE = re.compile(r"[\u0600-\u06FF]")
_WHITESPACE_RE = re.compile(r"\s+")


def to_record(source: str, text: str, category: str) -> dict[str, str]:
    """Build a unified corpus record.

    Args:
        source: Short source identifier, e.g. ``"cc100"``.
        text: The document or sentence text.
        category: Either ``"general"`` or ``"poetry"``.

    Returns:
        A dict with the unified schema keys.
    """
    return {"source": source, "text": text, "category": category}


def normalize(text: str) -> str:
    """Strip and collapse internal whitespace runs into single spaces.

    Newlines are collapsed too, so multi-paragraph documents should be joined
    deliberately before normalization if paragraph breaks matter.
    """
    return _WHITESPACE_RE.sub(" ", text).strip()


def has_urdu(text: str) -> bool:
    """Return True if the text contains at least one Urdu (Arabic-script) char."""
    return _URDU_RE.search(text) is not None


def word_count(text: str) -> int:
    """Return the number of whitespace-delimited tokens in ``text``."""
    return len(text.split())


def urdu_char_ratio(text: str) -> float:
    """Return the fraction of non-whitespace chars in the Arabic-script block.

    Returns 0.0 for text with no non-whitespace characters.
    """
    non_space = [c for c in text if not c.isspace()]
    if not non_space:
        return 0.0
    urdu = sum(1 for c in non_space if "\u0600" <= c <= "\u06ff")
    return urdu / len(non_space)


def open_text(path: Path) -> TextIO:
    """Open a plain or gzipped text file for reading UTF-8 (by extension)."""
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def write_jsonl(path: Path, records: Iterable[dict[str, str]]) -> int:
    """Write records as JSONL, gzipping when the path ends in ``.gz``.

    Args:
        path: Output path. ``.jsonl`` or ``.jsonl.gz``; parents are created.
        records: Iterable of schema dicts.

    Returns:
        The number of records written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    handle: TextIO
    if path.suffix == ".gz":
        handle = gzip.open(path, "wt", encoding="utf-8")
    else:
        handle = path.open("w", encoding="utf-8")

    with handle as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    return count


def read_jsonl(path: Path) -> Iterator[dict[str, str]]:
    """Yield records from a ``.jsonl`` or ``.jsonl.gz`` file, skipping blanks."""
    with open_text(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)
