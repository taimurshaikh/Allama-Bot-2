"""Held-out loss of a model on the poetry eval split, in tokens and characters.

    python eval/perplexity.py --model google/gemma-4-31B --label base
    python eval/perplexity.py --model google/gemma-4-31B --adapter outputs/sft/adapter --label allama

Each poem is scored as ``<BOS> poem <EOS>`` (the training format). Reports
mean NLL per token, perplexity, and **bits per character**. Bits per character
does not depend on the tokenizer, so it also compares fairly against models
with other vocabularies (e.g. Qalb or Alif, if run through the same script).
Results are appended to ``eval/runs/perplexity.jsonl``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from modeling import doc_markers, load_causal_lm  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--tokenizer")
    ap.add_argument("--label", required=True)
    ap.add_argument("--eval-file", default="data/dist/poetry_final/eval.jsonl.gz")
    ap.add_argument("--max-docs", type=int, default=0, help="0 = all")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", default="eval/runs/perplexity.jsonl")
    ap.add_argument("--load-in-4bit", action="store_true", help="NF4 base, as in QLoRA training")
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.adapter or args.model)
    bos, eos = doc_markers(tok)
    model = load_causal_lm(args.model, adapter=args.adapter, load_in_4bit=args.load_in_4bit)

    with gzip.open(args.eval_file, "rt", encoding="utf-8") as f:
        texts = [json.loads(line)["text"] for line in f if line.strip()]
    if args.max_docs:
        texts = texts[: args.max_docs]

    total_nll, total_tokens, total_chars = 0.0, 0, 0
    pad = eos
    for start in range(0, len(texts), args.batch_size):
        batch = texts[start:start + args.batch_size]
        seqs = [([bos] + tok(t, add_special_tokens=False)["input_ids"] + [eos])[: args.max_len]
                for t in batch]
        width = max(map(len, seqs))
        ids = torch.tensor([s + [pad] * (width - len(s)) for s in seqs])
        mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs])
        with torch.no_grad():
            logits = model(input_ids=ids.to(model.device), attention_mask=mask.to(model.device)).logits
            for row, seq in enumerate(seqs):  # per row: a full float log-softmax over 128K vocab is large
                n = len(seq) - 1
                nll = torch.nn.functional.cross_entropy(
                    logits[row, :n].float(), ids[row, 1:n + 1].to(logits.device), reduction="sum")
                total_nll += float(nll)
                total_tokens += n
        total_chars += sum(len(t) + 1 for t in batch)  # +1 for the end of poem
    res = {
        "label": args.label, "model": args.model, "adapter": args.adapter, "docs": len(texts),
        "nll_per_token": total_nll / total_tokens,
        "ppl": math.exp(total_nll / total_tokens),
        "bits_per_char": total_nll / math.log(2) / total_chars,
        "tokens_per_char": total_tokens / total_chars,
    }
    print(json.dumps(res, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
