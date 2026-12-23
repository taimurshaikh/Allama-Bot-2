"""Unit tests for Urdu text normalization."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "cleaning"))

from config import NormalizeConfig
from normalize_text import normalize_document, resolve_strip_diacritics

CFG = NormalizeConfig()


def test_canonicalizes_arabic_letters_to_urdu() -> None:
    # Arabic kaf + Arabic yeh + alef -> Urdu keheh + Urdu yeh + alef.
    out = normalize_document("\u0643\u064a\u0627", CFG)
    assert out == "\u06a9\u06cc\u0627"


def test_preserves_do_chashmi_heh_and_noon_ghunna() -> None:
    # do-chashmi heh (U+06BE) and noon ghunna (U+06BA) must survive.
    text = "\u062a\u06be \u0645\u06cc\u06ba"
    assert "\u06be" in normalize_document(text, CFG)
    assert "\u06ba" in normalize_document(text, CFG)


def test_strips_diacritics_when_enabled() -> None:
    # bism with kasra/sukun marks -> bare letters.
    text = "\u0628\u0650\u0633\u0652\u0645\u0650"
    assert normalize_document(text, CFG, strip_diacritics=True) == "\u0628\u0633\u0645"


def test_keeps_diacritics_for_poetry() -> None:
    text = "\u0628\u0650\u0633\u0652\u0645\u0650"
    assert normalize_document(text, CFG, strip_diacritics=False) == text


def test_strips_zero_width_chars() -> None:
    # ZWNJ between letters is removed.
    text = "\u0645\u06cc\u200c\u06ba"
    assert "\u200c" not in normalize_document(text, CFG)


def test_normalizes_digits_to_urdu() -> None:
    # ASCII 123 + Arabic-Indic 456 -> Urdu 123456.
    out = normalize_document("123\u0664\u0665\u0666", CFG)
    assert out == "\u06f1\u06f2\u06f3\u06f4\u06f5\u06f6"


def test_collapse_whitespace_preserves_newlines() -> None:
    out = normalize_document("\u0627\u0644\u0641   \u0628\n\n\u062c", CFG)
    assert out == "\u0627\u0644\u0641 \u0628\n\u062c"


def test_english_profile_leaves_text_intact() -> None:
    out = normalize_document("Visit https://x.com now 2006", CFG, lang="en")
    assert out == "Visit now 2006"


def test_resolve_strip_diacritics_modes() -> None:
    assert resolve_strip_diacritics("all", "poetry") is True
    assert resolve_strip_diacritics("none", "general") is False
    assert resolve_strip_diacritics("general", "general") is True
    assert resolve_strip_diacritics("general", "poetry") is False
