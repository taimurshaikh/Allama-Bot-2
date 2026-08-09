"""Unit tests for blend token-budget logic."""

import io
import sys
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "cleaning"))

from blend import fill_to_cap, reservoir_sample, source_token_caps
from config import load_config

CFG = load_config()


class FakeTokenizer:
    """Returns one token id per whitespace word."""

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [list(range(len(t.split()))) for t in texts]}


def test_source_caps_split_budget_by_ratio() -> None:
    sources = ["wikipedia", "makhzan", "cc100", "leipzig_newscrawl", "ufal", "wikipedia_en"]
    caps = source_token_caps(CFG, sources)
    assert caps["wikipedia_en"] == 30_000_000  # 10% of 300M
    assert caps["wikipedia"] == 81_000_000  # 30% of 270M
    assert caps["makhzan"] == 40_500_000  # 15% of 270M
    # Web pool 148.5M split 70/20/10.
    assert caps["cc100"] == 103_950_000
    assert caps["leipzig_newscrawl"] == 29_700_000
    assert caps["ufal"] == 14_850_000


def test_reservoir_sample_is_deterministic_and_bounded() -> None:
    records = [{"text": str(i)} for i in range(500)]
    a = reservoir_sample(iter(records), 100, Random(13))
    b = reservoir_sample(iter(records), 100, Random(13))
    assert len(a) == 100
    assert a == b  # same seed -> same sample
    assert reservoir_sample(iter(records[:50]), 100, Random(13)) == records[:50]


def test_fill_to_cap_stops_after_exceeding_budget() -> None:
    records = [{"text": " ".join(["w"] * 100)} for _ in range(2500)]
    out = io.StringIO()
    docs, tokens = fill_to_cap(records, cap_tokens=50_000, tokenizer=FakeTokenizer(), out=out)
    assert docs == 1000  # stops after the first over-cap batch
    assert tokens >= 50_000
    assert out.getvalue().count("\n") == docs


def test_fill_to_cap_takes_all_when_cap_high() -> None:
    records = [{"text": "one two three"} for _ in range(10)]
    out = io.StringIO()
    docs, tokens = fill_to_cap(records, cap_tokens=10_000, tokenizer=FakeTokenizer(), out=out)
    assert docs == 10
    assert tokens == 30
