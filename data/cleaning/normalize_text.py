"""Urdu-aware Unicode normalization.

The transforms are small pure functions composed by :func:`normalize_document`.
Urdu text in the wild mixes Arabic and Urdu letterforms, carries inconsistent
diacritics, and uses three different digit sets; this module canonicalizes all
of that to a single representation so downstream dedup and training see stable
tokens. English replay text (``lang="en"``) only gets script-agnostic cleanup.
"""

from __future__ import annotations

import re
import unicodedata

from config import NormalizeConfig

# Arabic letterforms -> their Urdu equivalents. Do-chashmi heh (U+06BE) and
# noon ghunna (U+06BA) are deliberately absent: they carry meaning in Urdu and
# must never be merged away.
_LETTER_MAP = {
    0x064A: "\u06cc",  # Arabic yeh    -> Urdu yeh (ی)
    0x0649: "\u06cc",  # alef maksura  -> Urdu yeh (ی)
    0x0643: "\u06a9",  # Arabic kaf    -> Urdu keheh (ک)
    0x0647: "\u06c1",  # Arabic heh    -> Urdu gol heh (ہ)
}

# Harakat (U+064B-U+0652) plus superscript alef (U+0670).
_DIACRITICS = {cp: None for cp in range(0x064B, 0x0653)}
_DIACRITICS[0x0670] = None

# Zero-width, bidi controls, and the BOM/word-joiner family.
_ZERO_WIDTH = {
    cp: None
    for cp in (
        *range(0x200B, 0x2010),  # ZWSP, ZWNJ, ZWJ, LRM, RLM
        *range(0x202A, 0x202F),  # bidi embedding/override controls
        *range(0x2060, 0x2065),  # word joiner and invisible operators
        0xFEFF,  # zero-width no-break space / BOM
    )
}

# C0/C1 control characters (keeping tab and newline) and the replacement char.
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\ufffd]")

_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")

_TATWEEL = "\u0640"

# Digit sets, indexed 0-9.
_ASCII_DIGITS = "0123456789"
_ARABIC_INDIC = "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669"
_URDU_DIGITS = "\u06f0\u06f1\u06f2\u06f3\u06f4\u06f5\u06f6\u06f7\u06f8\u06f9"

_DIGITS_TO_URDU = str.maketrans(_ASCII_DIGITS + _ARABIC_INDIC, _URDU_DIGITS * 2)
_DIGITS_TO_ASCII = str.maketrans(_ARABIC_INDIC + _URDU_DIGITS, _ASCII_DIGITS * 2)

# ASCII punctuation -> Urdu form, applied only right after an Urdu letter.
_PUNCT_MAP = {"?": "\u061f", ",": "\u060c", ";": "\u061b", ".": "\u06d4"}
_PUNCT_RE = re.compile(r"(?<=[\u0600-\u06ff])\s*([?,;.])")

_HSPACE_RE = re.compile(r"[^\S\n]+")
_SPACE_NEWLINE_RE = re.compile(r" *\n *")
_MULTI_NEWLINE_RE = re.compile(r"\n{2,}")


def canonicalize_letters(text: str) -> str:
    """Map Arabic letterforms to their Urdu equivalents."""
    return text.translate(_LETTER_MAP)


def remove_diacritics(text: str) -> str:
    """Drop Urdu/Arabic harakat and the superscript alef."""
    return text.translate(_DIACRITICS)


def remove_zero_width(text: str) -> str:
    """Drop zero-width, bidi, and BOM control characters."""
    return text.translate(_ZERO_WIDTH)


def remove_controls(text: str) -> str:
    """Drop C0/C1 control chars and U+FFFD, keeping tab and newline."""
    return _CONTROL_RE.sub("", text)


def strip_urls(text: str) -> str:
    """Replace inline URLs and emails with a space."""
    text = _URL_RE.sub(" ", text)
    return _EMAIL_RE.sub(" ", text)


def normalize_digits(text: str, target: str) -> str:
    """Unify digits to one set. ``target`` is ``urdu`` or ``ascii``."""
    if target == "urdu":
        return text.translate(_DIGITS_TO_URDU)
    if target == "ascii":
        return text.translate(_DIGITS_TO_ASCII)
    return text


def normalize_punctuation(text: str) -> str:
    """Convert ASCII punctuation to Urdu forms when it follows Urdu script."""
    return _PUNCT_RE.sub(lambda m: _PUNCT_MAP[m.group(1)], text)


def collapse_whitespace(text: str) -> str:
    """Collapse horizontal whitespace and blank lines, preserving line breaks."""
    text = _HSPACE_RE.sub(" ", text)
    text = _SPACE_NEWLINE_RE.sub("\n", text)
    text = _MULTI_NEWLINE_RE.sub("\n", text)
    return text.strip()


def normalize_document(
    text: str,
    cfg: NormalizeConfig,
    *,
    lang: str = "ur",
    strip_diacritics: bool = True,
) -> str:
    """Normalize one document.

    Args:
        text: Raw document text.
        cfg: Normalization switches.
        lang: ``ur`` applies the full Urdu pipeline; ``en`` (or any non-Urdu
            language) applies only script-agnostic cleanup so English replay
            text is not corrupted.
        strip_diacritics: Whether to remove harakat (resolved by the caller from
            ``cfg.strip_diacritics`` and the split).

    Returns:
        The normalized text, stripped of leading/trailing whitespace.
    """
    text = unicodedata.normalize(cfg.unicode_form, text)
    if cfg.strip_urls:
        text = strip_urls(text)
    if cfg.strip_zero_width:
        text = remove_zero_width(text)
    text = remove_controls(text)

    if lang == "ur":
        if cfg.canonicalize_urdu_letters:
            text = canonicalize_letters(text)
        if cfg.strip_tatweel:
            text = text.replace(_TATWEEL, "")
        if strip_diacritics:
            text = remove_diacritics(text)
        if cfg.normalize_digits != "keep":
            text = normalize_digits(text, cfg.normalize_digits)
        if cfg.normalize_punctuation:
            text = normalize_punctuation(text)

    if cfg.collapse_whitespace:
        text = collapse_whitespace(text)
    return text.strip()


def resolve_strip_diacritics(mode: str, split: str) -> bool:
    """Resolve the ``strip_diacritics`` mode for a split.

    ``all`` strips everywhere, ``none`` nowhere, ``general`` only for the
    non-poetry split (poetry keeps diacritics for meter/pronunciation).
    """
    if mode == "all":
        return True
    if mode == "none":
        return False
    return split != "poetry"
