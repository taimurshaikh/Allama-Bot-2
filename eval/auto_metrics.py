"""Automated checks on generation files (informational, not the pass bar).

    python eval/auto_metrics.py eval/runs/*.jsonl \\
        --train-file data/dist/poetry_final/train.jsonl.gz --out eval/runs/auto_metrics.md

Per model and prompt mode, over the generated part only (prompt lines removed):
  * urdu_ratio   share of Arabic-script letters (target >= 0.95)
  * repeat_frac  share of lines repeating an earlier line (target: degenerate in < 5% of samples)
  * distinct2    unique word bigrams / all bigrams
  * lines, tokens, eos_rate (model ended the poem by itself)
  * copy_rate    share of generated misras (>= 4 words) found verbatim in the
                 SFT train set. High copy rate means the model recites Rekhta
                 instead of writing; the A/B result should be read with it.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from textutil import distinct_n, norm_line, poem_lines, repeated_line_frac, urdu_ratio  # noqa: E402


def load_train_lines(path: str | None) -> set[str]:
    if not path:
        return set()
    lines = set()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for raw in f:
            for ln in poem_lines(json.loads(raw)["text"]):
                if len(ln.split()) >= 4:
                    lines.add(norm_line(ln))
    return lines


def sample_metrics(rec: dict, train_lines: set[str]) -> dict:
    n_prompt = len(poem_lines(rec["prompt"]))
    gen_lines = poem_lines(rec["display"])[n_prompt:]
    gen_text = "\n".join(gen_lines)
    long_lines = [ln for ln in gen_lines if len(ln.split()) >= 4]
    copied = sum(1 for ln in long_lines if norm_line(ln) in train_lines)
    rep = repeated_line_frac(gen_lines)
    return {
        "urdu_ratio": urdu_ratio(gen_text),
        "repeat_frac": rep,
        "degenerate": 1.0 if rep > 0.25 else 0.0,
        "distinct2": distinct_n(gen_text, 2),
        "lines": len(gen_lines),
        "tokens": rec.get("new_tokens", 0),
        "eos_rate": 1.0 if rec.get("finished_eos") else 0.0,
        "copy_rate": copied / len(long_lines) if long_lines and train_lines else 0.0,
    }


def summarize(records: list[dict], train_lines: set[str]) -> dict:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for rec in records:
        m = sample_metrics(rec, train_lines)
        groups[(rec["label"], rec["mode"])].append(m)
        groups[(rec["label"], "ALL")].append(m)
    out = {}
    for key, ms in sorted(groups.items()):
        out[key] = {k: sum(m[k] for m in ms) / len(ms) for k in ms[0]} | {"n": len(ms)}
    return out


def to_markdown(summary: dict, has_train: bool) -> str:
    cols = ["n", "urdu_ratio", "repeat_frac", "degenerate", "distinct2", "lines", "tokens", "eos_rate"]
    if has_train:
        cols.append("copy_rate")
    rows = ["| model | mode | " + " | ".join(cols) + " |", "|" + " --- |" * (len(cols) + 2)]
    for (label, mode), m in summary.items():
        vals = [f"{m[c]:.0f}" if c in ("n", "tokens") else f"{m[c]:.2f}" for c in cols]
        rows.append(f"| {label} | {mode} | " + " | ".join(vals) + " |")
    return "\n".join(rows) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--train-file", help="SFT train jsonl.gz for copy_rate")
    ap.add_argument("--out", help="write the markdown table here too")
    args = ap.parse_args()
    records = []
    for path in args.files:
        with open(path, encoding="utf-8") as f:
            records += [json.loads(line) for line in f if line.strip()]
    train_lines = load_train_lines(args.train_file)
    md = to_markdown(summarize(records, train_lines), bool(train_lines))
    print(md)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
