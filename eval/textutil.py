"""Small text helpers shared by the eval scripts (pure Python, no deps)."""

from __future__ import annotations

import re
from collections import Counter

_ARABIC_LETTER = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)


def display_text(prompt: str, completion: str, max_lines: int) -> str:
    """Prompt + completion as raters see it.

    Cuts at the first blank line of the completion (end of poem in the
    few-shot format), drops empty lines and keeps at most ``max_lines`` lines.
    """
    blank = completion.find("\n\n")
    if blank != -1:
        completion = completion[:blank]
    lines = [ln.strip() for ln in (prompt + completion).split("\n")]
    return "\n".join([ln for ln in lines if ln][:max_lines])


def poem_lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.split("\n") if ln.strip()]


def urdu_ratio(text: str) -> float:
    """Share of letters that are Arabic-script (1.0 for pure Urdu, 0.0 for English)."""
    letters = _LETTER.findall(text)
    if not letters:
        return 0.0
    return sum(1 for ch in letters if _ARABIC_LETTER.match(ch)) / len(letters)


def repeated_line_frac(lines: list[str]) -> float:
    """Fraction of lines that repeat an earlier line verbatim (degenerate loops)."""
    if not lines:
        return 0.0
    counts = Counter(lines)
    return sum(c - 1 for c in counts.values()) / len(lines)


def distinct_n(text: str, n: int = 2) -> float:
    """Unique word n-grams / total word n-grams."""
    words = text.split()
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    return len(set(grams)) / len(grams) if grams else 0.0


def norm_line(line: str) -> str:
    """Line key for copy detection: whitespace-collapsed, no trailing punctuation."""
    return " ".join(line.split()).strip("،۔.!؟?,")
