"""Generate completions for the fixed eval prompts with one model.

    python eval/generate.py --model unsloth/Meta-Llama-3.1-8B --label base \\
        --out eval/runs/base.jsonl
    python eval/generate.py --model unsloth/Meta-Llama-3.1-8B --label base_fewshot \\
        --fewshot-file eval/fewshot.txt --out eval/runs/base_fewshot.jsonl
    python eval/generate.py --model outputs/sft-merged --label allama \\
        --out eval/runs/allama.jsonl
    # or an unmerged adapter: --model outputs/cpt-merged --adapter outputs/sft/adapter

Every model gets identical sampling settings and seeds. Input is
``<BOS> [fewshot poems + blank line] prompt``, matching training, where every
poem starts right after BOS. Output records keep the raw completion and a
``display`` version (prompt + completion, cut at EOS, at a blank line, or at
``--max-lines``) which is what raters see.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from textutil import display_text  # noqa: E402


def load_prompts(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF id or local dir")
    ap.add_argument("--adapter", help="optional PEFT adapter dir on top of --model")
    ap.add_argument("--tokenizer", help="defaults to --model")
    ap.add_argument("--label", required=True, help="name recorded with each output")
    ap.add_argument("--prompts", default=str(Path(__file__).with_name("prompts.jsonl")))
    ap.add_argument("--fewshot-file", help="poems prepended to every prompt (baseline only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=3, help="samples per prompt")
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--max-lines", type=int, default=12, help="lines shown to raters, prompt included")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--load-in-4bit", action="store_true")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = {"dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32}
    if torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    prefix = ""
    if args.fewshot_file:
        prefix = Path(args.fewshot_file).read_text(encoding="utf-8").strip() + "\n\n"

    prompts = load_prompts(args.prompts)
    jobs = [(p, s) for s in range(args.samples) for p in prompts]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out:
        for start in range(0, len(jobs), args.batch_size):
            batch = jobs[start:start + args.batch_size]
            sample_idx = batch[0][1]
            torch.manual_seed(args.seed + start)
            ids = [[tok.bos_token_id] + tok(prefix + p["prompt"], add_special_tokens=False)["input_ids"]
                   for p, _ in batch]
            width = max(map(len, ids))
            input_ids = torch.tensor([[tok.pad_token_id] * (width - len(x)) + x for x in ids])
            attn = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in ids])
            with torch.no_grad():
                gen = model.generate(
                    input_ids=input_ids.to(model.device),
                    attention_mask=attn.to(model.device),
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    repetition_penalty=args.repetition_penalty,
                    max_new_tokens=args.max_new_tokens,
                    eos_token_id=tok.eos_token_id,
                    pad_token_id=tok.pad_token_id,
                )
            for row, (p, s) in zip(gen[:, width:].tolist(), batch):
                finished = tok.eos_token_id in row
                if finished:
                    row = row[:row.index(tok.eos_token_id)]
                completion = tok.decode(row, skip_special_tokens=True)
                rec = {
                    "label": args.label,
                    "prompt_id": p["id"],
                    "mode": p["mode"],
                    "sample": s,
                    "prompt": p["prompt"],
                    "completion": completion,
                    "display": display_text(p["prompt"], completion, args.max_lines),
                    "new_tokens": len(row),
                    "finished_eos": finished,
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"{min(start + args.batch_size, len(jobs))}/{len(jobs)} (sample {sample_idx})", flush=True)
    meta = {k: v for k, v in vars(args).items()}
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
