"""Merge a trained LoRA adapter into 16-bit base weights.

    python -m training.merge --config configs/cpt_llama31_8b.yaml
    python -m training.merge --config configs/sft_poetry.yaml

Loads the base model named in ``model.name`` in bf16 (never the 4-bit copy the
adapter was trained against, so the merged weights keep full precision), applies
``<output_dir>/adapter`` (LoRA matrices plus any fully trained embed/lm_head),
and writes a plain transformers checkpoint to ``merge.output_dir``. Needs ~17 GB
of GPU or CPU memory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from training.config import get, load_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--adapter", help="adapter dir (default: <output_dir>/adapter)")
    ap.add_argument("--out", help="output dir (default: merge.output_dir)")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter = args.adapter or str(Path(get(cfg, "output_dir")) / "adapter")
    out = args.out or get(cfg, "merge.output_dir")
    base_name = get(cfg, "model.name")
    print(f"base={base_name} adapter={adapter} -> {out}")

    dtype = torch.bfloat16 if (not torch.cuda.is_available() or torch.cuda.is_bf16_supported()) else torch.float16
    base = AutoModelForCausalLM.from_pretrained(base_name, dtype=dtype, device_map="auto")
    model = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    model.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(get(cfg, "model.tokenizer") or base_name).save_pretrained(out)
    print(f"merged model saved to {out}")


if __name__ == "__main__":
    main()
