"""Tests for the eval harness: text metrics, blinding and A/B scoring."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))

from auto_metrics import sample_metrics
from build_prompts import build
from make_ab import build_pairs
from score_ab import fleiss_kappa, score, sign_test_p, wilson
from textutil import display_text, ghazal_structure, repeated_line_frac, urdu_ratio

SHER = "دل ناداں تجھے ہوا کیا ہے\nآخر اس درد کی دوا کیا ہے"


def test_display_text_cuts_blank_line_and_max_lines():
    assert display_text("الف\n", "ب\nج\n\nEnglish", 10) == "الف\nب\nج"
    assert display_text("", "\n".join("abcdefgh"), 3) == "a\nb\nc"


def test_urdu_ratio_and_repetition():
    assert urdu_ratio(SHER) == 1.0
    assert urdu_ratio("hello world") == 0.0
    assert repeated_line_frac(["a", "b", "a", "a"]) == 0.5


def test_copy_rate_counts_train_lines():
    rec = {"prompt": "", "display": SHER, "new_tokens": 20, "finished_eos": True}
    m = sample_metrics(rec, {"دل ناداں تجھے ہوا کیا ہے"})
    assert m["copy_rate"] == 0.5 and m["eos_rate"] == 1.0


def _gens(label):
    return {(f"q{i}", 0): {"label": label, "prompt_id": f"q{i}", "sample": 0, "mode": "misra",
                           "prompt": "سطر\n", "display": "سطر\nجواب " + "ا" * (i + 1)} for i in range(40)}


def test_pairs_are_blinded_and_balanced():
    items, key = build_pairs(_gens("A"), _gens("B"), [0], seed=1)
    assert len(items) == 40
    assert all(set(it) == {"id", "opening", "left", "right"} for it in items)   # no labels in the sheet
    lefts = sum(1 for k in key.values() if k["left"] == "A")
    assert 10 <= lefts <= 30
    assert items[0]["opening"] == ["سطر"]


def test_score_counts_wins_ties_and_pass():
    key = {"sheet_id": "s", "pairs": {f"p{i}": {"left": "allama" if i % 2 else "base", "right": "base" if i % 2 else "allama",
                                                "mode": "misra"} for i in range(10)}}
    def pick_allama(i):
        return "left" if i % 2 else "right"
    r1 = {"sheet_id": "s", "rater": "a", "responses": {f"p{i}": pick_allama(i) if i < 7 else "tie" for i in range(10)}}
    r2 = {"sheet_id": "s", "rater": "b", "responses": {f"p{i}": pick_allama(i) if i < 6 else ("left" if i % 2 == 0 else "right") for i in range(10)}}
    res = score(key, [r1, r2], "allama")
    o = res["overall"]
    assert (o["wins"], o["losses"], o["ties"]) == (13, 4, 3)
    assert abs(o["win_rate_ties_half"] - 14.5 / 20) < 1e-9
    assert res["pass"] is True
    assert res["fleiss_kappa"] is not None


def test_stats_helpers():
    assert abs(sign_test_p(10, 0) - 1 / 1024) < 1e-12
    assert sign_test_p(0, 0) == 1.0
    lo, hi = wilson(60, 100)
    assert 0.50 < lo < 0.51 and 0.69 < hi < 0.70
    assert fleiss_kappa([[2, 0], [0, 2], [2, 0]]) == 1.0


def test_build_prompts_mix():
    words = ["دل", "شام", "رات", "چاند", "غم", "خواب", "ہوا", "پھول", "سفر"]
    recs = []
    for i in range(40):
        for form, src in (("ghazal", "rekhta_crawl_ghazals"), ("nazm", "rekhta_crawl_nazms")):
            lines = [" ".join([words[(i + j + k) % 9] for k in range(5)] + ["ا" * (i + 1)]) for j in range(8)]
            recs.append({"poet": f"{form}{i}", "form": form, "source": src, "text": "\n".join(lines)})
    prompts = build(recs)
    modes = [p["mode"] for p in prompts]
    assert modes.count("free_gen") == 6 and modes.count("misra") == 12
    assert modes.count("sher") == 6 and modes.count("nazm") == 4
    assert all(p["prompt"].endswith("\n") for p in prompts if p["mode"] != "free_gen")
    assert len({p["poet"] for p in prompts if "poet" in p}) == 22


def test_ghazal_structure_finds_radif_and_qafiya():
    poem = ["دل ناداں تجھے ہوا کیا ہے", "آخر اس درد کی دوا کیا ہے",
            "ہم ہیں مشتاق اور وہ بیزار", "یا الٰہی یہ ماجرا کیا ہے",
            "میں بھی منہ میں زبان رکھتا ہوں", "کاش پوچھو کہ مدعا کیا ہے"]
    g = ghazal_structure(poem)
    assert g["radif"] == ["کیا", "ہے"]
    assert g["qafiya"] == "ا"  # ہوا / دوا / ماجرا / مدعا: the matla's extra shared "و" is not the rhyme
    assert g["rhyme_lines"] == [0, 1, 3, 5]
    assert all(g["keeps"][i]["radif"] and g["keeps"][i]["qafiya"] for i in (0, 1, 3, 5))
    broken = ghazal_structure(poem[:3] + ["یہ کوئی اور بات ہے"])
    assert not broken["keeps"][3]["radif"]
    assert ghazal_structure(["ایک ہی مصرع"])["radif"] == []


def test_playground_app_key_and_analysis():
    import pytest

    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from playground import analyse_poem, make_app

    poem = analyse_poem("دل ناداں تجھے ہوا کیا ہے\n", "آخر اس درد کی دوا کیا ہے", True, 9,
                        {"آخر اس درد کی دوا کیا ہے"})
    assert poem["radif"] == "کیا ہے" and poem["copied_lines"] == 1 and poem["generated_lines"] == 1
    assert poem["lines"][0]["from_prompt"] and not poem["lines"][1]["from_prompt"]

    class FakePoet:
        base, adapter = "base", None

        def generate(self, **kw):
            return {"prompt": kw["prompt"], "n": kw["n"]}

    client = TestClient(make_app(FakePoet(), "k"))
    assert client.get("/").status_code == 403
    assert client.get("/?key=k").status_code == 200
    assert client.post("/generate?key=k", json={"prompt": "x", "n": 2}).json() == {"prompt": "x", "n": 2}
    assert client.post("/generate?key=k", json={"n": 99}).status_code == 422
