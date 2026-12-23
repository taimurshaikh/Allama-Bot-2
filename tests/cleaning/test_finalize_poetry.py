"""Unit tests for the final poetry quality gate and the Rekhta page parser."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "data" / "cleaning"))
sys.path.insert(0, str(_ROOT / "data" / "downloaders"))

from crawl_rekhta import parse_poem
from finalize_poetry import quality_reason

GHAZAL = "دل ناداں تجھے ہوا کیا ہے\nآخر اس درد کی دوا کیا ہے"


def test_clean_ghazal_passes() -> None:
    assert quality_reason(GHAZAL) == ""


def test_malformed_records_are_flagged() -> None:
    assert quality_reason("دل ناداں تجھے ہوا کیا ہے") == "too_few_lines"
    assert quality_reason(GHAZAL + "\n<br>اور") == "html"
    assert quality_reason(GHAZAL + "\nदिल नादाँ") == "devanagari"
    assert quality_reason(GHAZAL + "\ndil-e-nadan tujhe hua kya hai") == "latin"
    assert quality_reason("علم را بر تن زنی مارے بود\nعلم را بر دل زنی یارے بود") == "persian"
    assert quality_reason("رانجھا رانجھا کر دی نی میں آپے رانجھا ہوئی\nرانجھا میں وچ میں رانجھے وچ ہور خیال نہ کوئی") == "punjabi"
    assert quality_reason("یہ ایک نثر کا جملہ ہے۔\nیہ دوسرا جملہ ہے۔") == "prose"
    long = " ".join(["لفظ"] * 31)
    assert quality_reason(GHAZAL + "\n" + long) == "long_line"


def test_parse_poem_reads_hidden_urdu_block() -> None:
    inner = (
        "&lt;div class=&#39;pMC&#39; data-roman=&#39;off&#39;&gt;&lt;div class=&#39;w&#39;&gt;"
        "&lt;div class=&#39;c&#39;&gt;&lt;p data-l=&#39;1&#39;&gt;&lt;span&gt;دل &lt;/span&gt;"
        "&lt;span&gt;ناداں&lt;/span&gt;&lt;/p&gt;&lt;p data-l=&#39;2&#39;&gt;&lt;span&gt;آخر"
        "&lt;/span&gt;&lt;/p&gt;&lt;/div&gt;&lt;/div&gt;&lt;/div&gt;"
    )
    page = f'<input type="hidden" data-hidden="{inner}">'
    assert parse_poem(page) == "دل ناداں\nآخر"
    assert parse_poem("<html>no poem</html>") == ""
