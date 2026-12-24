"""Tokenizer fertility of each candidate base model on the held-out poetry set.

    python eval/base_compare/fertility.py --eval-file data/dist/poetry_final/eval.jsonl.gz

For every tokenizer, counts tokens per word, per misra (line) and per character,
plus the share of words that are split into 3+ tokens and the number of
distinct Urdu letters that cost more than one token on their own. Fewer tokens
per word means more poetry per 2,048-token window and per training dollar.
Writes eval/base_compare/results/fertility.json and prints a Markdown table.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import CANDIDATES  # noqa: E402

# Urdu alphabet plus the common diacritic-free extras (ہ ھ ے ں ۓ etc.).
URDU_LETTERS = "ابپتٹثجچحخدڈذرڑزژسشصضطظعغفقکگلمنںوہھءیےۓآأؤئ"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-file", default="data/dist/poetry_final/eval.jsonl.gz")
    ap.add_argument("--out", default=str(Path(__file__).parent / "results" / "fertility.json"))
    args = ap.parse_args()

    from transformers import AutoTokenizer

    with gzip.open(args.eval_file, "rt", encoding="utf-8") as f:
        texts = [json.loads(line)["text"] for line in f if line.strip()]
    lines = [ln for t in texts for ln in t.split("\n") if ln.strip()]
    words = [w for ln in lines for w in ln.split()]
    n_chars = sum(len(t) for t in texts)
    print(f"{len(texts)} poems, {len(lines)} misras, {len(words)} words, {n_chars} chars", file=sys.stderr)

    results = []
    for label, repo, *_ in CANDIDATES:
        tok = AutoTokenizer.from_pretrained(repo)
        enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
        n_tok_docs = sum(len(enc(t)) for t in texts)
        line_lens = [len(enc(ln)) for ln in lines]
        # Words are tokenized with a leading space, as they appear mid-line.
        word_lens = [len(enc(" " + w)) for w in words[:200_000]]
        multi_letters = [c for c in URDU_LETTERS if len(enc(c)) > 1]
        r = {
            "label": label, "repo": repo, "vocab_size": len(tok),
            "tokens_per_char": n_tok_docs / n_chars,
            "tokens_per_word": n_tok_docs / len(words),
            "tokens_per_misra": sum(line_lens) / len(line_lens),
            "words_split_3plus": sum(n >= 3 for n in word_lens) / len(word_lens),
            "letters_over_1_token": len(multi_letters),
            "letters_over_1_token_list": "".join(multi_letters),
            "eval_tokens": n_tok_docs,
        }
        results.append(r)
        print(json.dumps(r, ensure_ascii=False), file=sys.stderr)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    base = next(r for r in results if r["label"] == "llama-3.1-8b")
    print("| Model | Vocab | Tokens/word | Tokens/misra | Tokens/char | Words in 3+ tokens | Letters >1 token | vs Llama 3.1 |")
    print("|---|---|---|---|---|---|---|---|")
    for r in sorted(results, key=lambda r: r["tokens_per_word"]):
        print(f"| {r['label']} | {r['vocab_size']:,} | {r['tokens_per_word']:.2f} | {r['tokens_per_misra']:.1f} | "
              f"{r['tokens_per_char']:.3f} | {r['words_split_3plus']:.1%} | {r['letters_over_1_token']} | "
              f"{r['eval_tokens'] / base['eval_tokens']:.0%} |")


if __name__ == "__main__":
    main()
