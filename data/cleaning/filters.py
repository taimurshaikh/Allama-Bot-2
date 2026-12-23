"""Quality filters for the clean stage.

Each filter is a hard reject with a named reason so drops are counted and
auditable rather than silently discarded. :func:`check_document` runs the
checks cheapest-first and returns the first failing reason (or empty on pass).
The heuristics follow the Gopher / MassiveText quality-filter family, adapted
for Urdu.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import urdu_char_ratio, word_count
from config import FilterConfig

PASS = ""

_DIGIT_RE = re.compile(r"[0-9\u0660-\u0669\u06f0-\u06f9]")


def digit_ratio(text: str) -> float:
    """Fraction of non-whitespace characters that are digits (any script)."""
    non_space = sum(1 for c in text if not c.isspace())
    if non_space == 0:
        return 0.0
    return len(_DIGIT_RE.findall(text)) / non_space


def symbol_to_word_ratio(text: str) -> float:
    """Ratio of hash and ellipsis symbols to words (MassiveText heuristic)."""
    words = word_count(text)
    if words == 0:
        return 0.0
    symbols = text.count("#") + text.count("\u2026") + text.count("...")
    return symbols / words


def mean_word_length(text: str) -> float:
    """Mean length of whitespace-delimited words."""
    words = text.split()
    if not words:
        return 0.0
    return sum(len(w) for w in words) / len(words)


def dup_line_fraction(text: str) -> float:
    """Fraction of non-blank lines that are exact duplicates of an earlier line."""
    lines = [line for line in text.split("\n") if line.strip()]
    if len(lines) <= 1:
        return 0.0
    seen: set[str] = set()
    duplicates = 0
    for line in lines:
        if line in seen:
            duplicates += 1
        else:
            seen.add(line)
    return duplicates / len(lines)


def top_ngram_char_fraction(text: str, n: int = 5) -> float:
    """Fraction of word characters contained in the most repeated word n-gram."""
    words = text.split()
    if len(words) < n:
        return 0.0
    total_chars = sum(len(w) for w in words)
    if total_chars == 0:
        return 0.0
    counts: Counter[tuple[str, ...]] = Counter(
        tuple(words[i : i + n]) for i in range(len(words) - n + 1)
    )
    gram, count = counts.most_common(1)[0]
    if count <= 1:
        return 0.0
    return count * sum(len(w) for w in gram) / total_chars


def check_document(text: str, cfg: FilterConfig, *, lang: str = "ur") -> str:
    """Return the reason this document should be dropped, or PASS if it is kept.

    Args:
        text: Normalized document text.
        cfg: Filter thresholds (already patched with any source overrides).
        lang: ``ur`` applies the Urdu-script ratio check; other languages skip
            it so English replay text is not rejected.
    """
    if not text:
        return "empty"
    if len(text) < cfg.min_chars:
        return "min_chars"
    if word_count(text) < cfg.min_words:
        return "min_words"
    if lang == "ur" and urdu_char_ratio(text) < cfg.min_urdu_char_ratio:
        return "urdu_ratio"
    if digit_ratio(text) > cfg.max_digit_ratio:
        return "digit_ratio"
    if symbol_to_word_ratio(text) > cfg.max_symbol_to_word_ratio:
        return "symbol_ratio"
    mean_len = mean_word_length(text)
    if mean_len < cfg.min_mean_word_len or mean_len > cfg.max_mean_word_len:
        return "mean_word_len"
    if dup_line_fraction(text) > cfg.max_dup_line_frac:
        return "dup_lines"
    if top_ngram_char_fraction(text, 5) > cfg.max_dup_5gram_char_frac:
        return "dup_5gram"
    return PASS
