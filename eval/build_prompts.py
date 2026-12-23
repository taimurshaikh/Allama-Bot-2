"""Build the fixed eval prompt set (``eval/prompts.jsonl``) from held-out poems.

    python eval/build_prompts.py --eval-file data/dist/poetry_final/eval.jsonl.gz

Continuation prompts are opening lines of poems in the eval split. No misra of
those poems appears in the SFT train set or the CPT corpus (see
docs/dataset.md), so a model cannot win by reciting a memorized continuation.
Famous openings would be in training data and would test recall, not writing.

Mix (28 prompts):
  * 6  free_gen      empty prompt (BOS only): write a poem from scratch
  * 12 misra         first misra of a ghazal: finish the sher and go on
  * 6  sher          the matla (first two misras) of a ghazal: keep radif/qafiya
  * 4  nazm          first two lines of a nazm

Selection is deterministic (sorted by a hash of the text, one poem per poet),
and restricted to Rekhta sources because the web-mined verse is noisier.
The rest of each poem is stored as ``reference`` for analysis; raters never see it.

With ``--train-file`` it also writes ``eval/fewshot.txt``: two short train
ghazals used as a few-shot prefix for the *base* model baseline, so the
comparison is not just "Urdu poem vs English ramble".
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path

REKHTA = {"rekhta_crawl_ghazals", "rekhta_crawl_nazms", "rekhta_pranjalya_ghazals",
          "rekhta_pranjalya_nazms", "ghazals_rekhta"}
_BAD = re.compile(r"[A-Za-z0-9\u06f0-\u06f9()\[\]{}<>«»\"]")

PLAN = [("misra", "ghazal", 12, 1), ("sher", "ghazal", 6, 2), ("nazm", "nazm", 4, 2)]
N_FREE = 6


def usable(text: str, min_lines: int) -> bool:
    lines = text.split("\n")
    if len(lines) < min_lines or _BAD.search(text):
        return False
    return all(4 <= len(line.split()) <= 12 for line in lines[:4])


def build(records: list[dict]) -> list[dict]:
    pool = sorted(
        (r for r in records if r.get("source") in REKHTA),
        key=lambda r: hashlib.sha1(r["text"].encode("utf-8")).hexdigest(),
    )
    prompts = [{"id": f"free_{i + 1:02d}", "mode": "free_gen", "prompt": ""} for i in range(N_FREE)]
    used_poets: set[str] = set()
    for mode, form, count, n_lines in PLAN:
        picked = 0
        for rec in pool:
            if picked == count:
                break
            poet = rec.get("poet", "")
            if rec.get("form") != form or poet in used_poets or not usable(rec["text"], 6):
                continue
            lines = rec["text"].split("\n")
            prompts.append({
                "id": f"{mode}_{picked + 1:02d}",
                "mode": mode,
                "prompt": "\n".join(lines[:n_lines]) + "\n",
                "poet": poet,
                "source": rec["source"],
                "reference": "\n".join(lines[n_lines:]),
            })
            used_poets.add(poet)
            picked += 1
        if picked < count:
            raise SystemExit(f"only found {picked}/{count} prompts for {mode}")
    return prompts


def fewshot(records: list[dict], n: int = 2) -> list[str]:
    pool = sorted(
        (r for r in records if r.get("source") == "rekhta_crawl_ghazals" and r.get("form") == "ghazal"),
        key=lambda r: hashlib.sha1(("fewshot" + r["text"]).encode("utf-8")).hexdigest(),
    )
    out = []
    for rec in pool:
        if 6 <= len(rec["text"].split("\n")) <= 8 and usable(rec["text"], 6):
            out.append(rec["text"])
        if len(out) == n:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-file", default="data/dist/poetry_final/eval.jsonl.gz")
    ap.add_argument("--out", default=str(Path(__file__).with_name("prompts.jsonl")))
    ap.add_argument("--train-file", help="also write eval/fewshot.txt from this train file")
    args = ap.parse_args()
    with gzip.open(args.eval_file, "rt", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    prompts = build(records)
    with open(args.out, "w", encoding="utf-8") as f:
        for p in prompts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"wrote {len(prompts)} prompts to {args.out}")
    if args.train_file:
        with gzip.open(args.train_file, "rt", encoding="utf-8") as f:
            train = [json.loads(line) for line in f if line.strip()]
        path = Path(args.out).with_name("fewshot.txt")
        path.write_text("\n\n".join(fewshot(train)) + "\n", encoding="utf-8")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
