"""Unit tests for poetry line-level dedup and the Iqbal poem splitter."""

import gzip
import importlib.util
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "data" / "cleaning"))
sys.path.insert(0, str(_ROOT / "data"))

from config import load_config
from dedup import dedup_split, poetry_line_key, poetry_line_keys

_spec = importlib.util.spec_from_file_location(
    "download_iqbal_kulliyat", _ROOT / "data" / "downloaders" / "download_iqbal_kulliyat.py"
)

POEM = "دل ناداں تجھے ہوا کیا ہے\nآخر اس درد کی دوا کیا ہے\nہم ہیں مشتاق اور وہ بیزار\nیا الٰہی یہ ماجرا کیا ہے"


def test_line_key_ignores_spacing_diacritics_and_punctuation() -> None:
    assert poetry_line_key("دلِ ناداں، تجھے ہُوا کیا ہے؟") == poetry_line_key("دل ناداں تجھے ہوا کیاہے")
    assert poetry_line_key("غالبؔ") == poetry_line_key("غالب")


def test_short_lines_are_ignored() -> None:
    assert poetry_line_keys("غزل\nدل ناداں تجھے ہوا کیا ہے", min_words=3) == [
        poetry_line_key("دل ناداں تجھے ہوا کیا ہے")
    ]


def _write(path: Path, texts: list[str]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for t in texts:
            f.write(json.dumps({"poet": "p", "form": "ghazal", "text": t}, ensure_ascii=False) + "\n")


def test_couplet_inside_kept_poem_is_dropped(tmp_path: Path) -> None:
    split = tmp_path / "clean" / "poetry"
    split.mkdir(parents=True)
    _write(split / "ghazals_rekhta.jsonl.gz", [POEM])
    # Same first sher with different spacing/diacritics, plus an unrelated sher.
    _write(
        split / "khurram_couplets.jsonl.gz",
        [
            "دلِ ناداں تجھے ہُوا کیا ہے\nآخر اس درد کی دوا کیاہے",
            "ہزاروں خواہشیں ایسی کہ ہر خواہش پہ دم نکلے\nبہت نکلے مرے ارمان لیکن پھر بھی کم نکلے",
        ],
    )
    stats = dedup_split(split, tmp_path / "dedup", load_config(), None)
    assert stats["ghazals_rekhta"]["kept"] == 1
    assert stats["khurram_couplets"]["line_dupes"] == 1
    assert stats["khurram_couplets"]["kept"] == 1


def test_iqbal_split_drops_index_and_titles() -> None:
    module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(module)
    lines = [
        " پہلا مصرع فہرست میں",  # indented index line
        "ہمالہ",  # title
        "اے ہمالہ اے فصیلِ کشورِ ہندوستاں",
        "چُومتا ہے تیری پیشانی کو جھُک کر آسماں",
        "",
        "گلِ رنگیں",
        "تو شناسائے خراشِ عقدۂ مشکل نہیں",
        "اے گلِ رنگیں ترے پہلو میں شاید دل نہیں",
    ]
    poems = list(module.split_poems(lines))
    assert len(poems) == 2
    assert poems[0].startswith("اے ہمالہ")
    assert "ہمالہ\n" not in poems[0]
