"""Unit tests for the quality filters."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "cleaning"))

from config import FilterConfig
from filters import PASS, check_document

CFG = FilterConfig()


def test_clean_urdu_sentence_passes() -> None:
    text = "\u0645\u06cc\u06ba \u0622\u062c \u0628\u0627\u0632\u0627\u0631 \u06af\u06cc\u0627 \u0627\u0648\u0631 \u06a9\u0686\u06be \u067e\u06be\u0644 \u062e\u0631\u06cc\u062f\u06d2"
    assert check_document(text, CFG) == PASS


def test_latin_only_rejected_by_urdu_ratio() -> None:
    assert check_document("this is an english sentence here", CFG) == "urdu_ratio"


def test_too_short_rejected() -> None:
    assert check_document("\u0633\u0644\u0627\u0645", CFG) == "min_chars"


def test_numeric_junk_rejected() -> None:
    # Mostly digits with little Urdu, like Leipzig newscrawl list rows.
    text = "01 02 03 04 05 06 07 08 09 10 11 12 13 14"
    assert check_document(text, CFG) != PASS


def test_duplicate_lines_rejected() -> None:
    line = "\u06cc\u06c1 \u0627\u06cc\u06a9 \u062c\u0645\u0644\u06c1 \u0627\u0686\u06be\u0627 \u06c1\u06d2"
    text = "\n".join([line] * 10)
    assert check_document(text, CFG) == "dup_lines"


def test_repeated_ngram_rejected() -> None:
    phrase = "\u0645\u062d\u0628\u062a \u062f\u0648\u0633\u062a\u06cc \u062e\u0648\u0634\u06cc \u063a\u0645\u06af\u06cc\u0646 \u0632\u0646\u062f\u06af\u06cc"
    text = " ".join([phrase] * 6)
    assert check_document(text, CFG) == "dup_5gram"


def test_english_lang_skips_urdu_ratio() -> None:
    text = "this is a perfectly fine english replay sentence about history"
    assert check_document(text, CFG, lang="en") == PASS
