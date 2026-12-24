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


def _common_suffix_words(lines: list[list[str]]) -> list[str]:
    out: list[str] = []
    for i in range(1, min(map(len, lines)) + 1):
        words = {ln[-i] for ln in lines}
        if len(words) != 1:
            break
        out.insert(0, lines[0][-i])
    return out


def _common_suffix_chars(words: list[str]) -> str:
    out = ""
    for i in range(1, min(map(len, words)) + 1):
        chars = {w[-i] for w in words}
        if len(chars) != 1:
            break
        out = words[0][-i] + out
    return out


def ghazal_structure(lines: list[str]) -> dict:
    """Find the radif and qafiya of a ghazal-shaped poem.

    In a ghazal both lines of the opening couplet (matla) and the second line of
    every later couplet end the same way: the *radif* is the exact word(s)
    repeated at the end, and the *qafiya* is the rhyme just before it (shared
    final letters of the preceding word). Only these "rhyme lines" (1, 2, 4,
    6, ...) are checked. This is spelling-based: rhymes that sound alike but are
    spelled differently (صحرا / اللہ) count as broken. Returns the radif words, the qafiya letters and, per
    rhyme line, whether it keeps the pattern. Empty radif/qafiya mean none found.
    """
    words = [ln.split() for ln in lines]
    idx = [i for i in range(len(lines)) if (i == 0 or i % 2 == 1) and words[i]]
    if len(idx) < 2:
        return {"radif": [], "qafiya": "", "rhyme_lines": idx, "keeps": {}}
    # The radif is fixed by the matla (lines 1-2); later lines are checked against it.
    radif = _common_suffix_words([words[0], words[1]]) if words[1] else []
    k = len(radif)
    before = [words[i][-k - 1] for i in idx[:2] if len(words[i]) > k]
    matla_rhyme = _common_suffix_chars(before) if len(before) == 2 else ""
    # The matla pair can share more letters than the rhyme itself (ہوا / دوا share
    # "وا", the ghazal rhymes on "ا"), so take the longest ending of the matla
    # rhyme that more than half of all rhyme lines share.
    pre = [words[i][-k - 1] for i in idx if len(words[i]) > k and (k == 0 or words[i][-k:] == radif)]
    qafiya = ""
    for n in range(len(matla_rhyme), 0, -1):
        cand = matla_rhyme[-n:]
        if sum(w.endswith(cand) for w in pre) * 2 > len(idx):
            qafiya = cand
            break
    keeps = {}
    for i in idx:
        w = words[i]
        ok_radif = k == 0 or w[-k:] == radif
        ok_qafiya = bool(qafiya) and len(w) > k and w[-k - 1].endswith(qafiya)
        keeps[i] = {"radif": ok_radif and k > 0, "qafiya": ok_qafiya}
    return {"radif": radif, "qafiya": qafiya, "rhyme_lines": idx, "keeps": keeps}
