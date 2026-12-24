"""Tokenize, chunk and save a training stage's datasets.

Run once per config before training (CPU only, a few minutes)::

    python -m training.prepare_data --config configs/sft_poetry.yaml

Writes ``<data.prepared_dir>/train`` and ``<data.prepared_dir>/eval_<name>``
(HF ``datasets`` saved to disk, one row per chunk, column ``input_ids``) plus
``stats.json`` with token counts and a step estimate.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from training.config import get, load_config
from training.data import chunk_stats, in_holdout, iter_jsonl, newline_token_ids, split_ids


def _tokenize_fn(tokenizer, max_len: int, newline_ids: set[int]):
    # Document start marker: BOS where the tokenizer has one (Gemma); otherwise EOS,
    # which is how BOS-less models such as Qwen separate pretraining documents.
    eos = tokenizer.eos_token_id
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else eos

    def fn(batch):
        enc = tokenizer(batch["text"], add_special_tokens=False)["input_ids"]
        out_ids, out_src = [], []
        for ids, src in zip(enc, batch["source"]):
            for chunk in split_ids(ids, max_len, bos, eos, newline_ids):
                out_ids.append(chunk)
                out_src.append(src)
        return {"input_ids": out_ids, "source": out_src}

    return fn


def _records(paths: list[str], holdout: int, want_holdout: bool | None, max_docs: int | None):
    """Records from ``paths``; ``want_holdout`` None = all, True/False = that side of the split."""
    n = 0
    for rec in iter_jsonl(paths):
        text = (rec.get("text") or "").strip()
        if not text:
            continue
        if want_holdout is not None and in_holdout(text, holdout) != want_holdout:
            continue
        yield {"text": text, "source": rec.get("source", Path(paths[0]).stem)}
        n += 1
        if max_docs and n >= max_docs:
            return


def build_split(name, gen_kwargs, tokenizer, max_len, newline_ids, num_proc, out_dir, seed, global_batch):
    from datasets import Dataset

    ds = Dataset.from_generator(_records, gen_kwargs=gen_kwargs)
    ds = ds.map(
        _tokenize_fn(tokenizer, max_len, newline_ids),
        batched=True,
        batch_size=1000,
        remove_columns=ds.column_names,
        num_proc=num_proc,
        desc=f"tokenize {name}",
    )
    ds = ds.shuffle(seed=seed).flatten_indices()
    ds.save_to_disk(str(out_dir / name))
    lengths = [len(x) for x in ds["input_ids"]]
    stats = chunk_stats(lengths, max_len, global_batch)
    by_source: dict[str, int] = {}
    for src, n in zip(ds["source"], lengths):
        by_source[src] = by_source.get(src, 0) + n
    stats["tokens_by_source"] = dict(sorted(by_source.items(), key=lambda kv: -kv[1]))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*", help="dotted key=value overrides")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)

    from transformers import AutoTokenizer

    tok_name = get(cfg, "data.tokenizer") or get(cfg, "model.name")
    tokenizer = AutoTokenizer.from_pretrained(tok_name)
    max_len = int(get(cfg, "model.max_seq_length", 2048))
    newline_ids = newline_token_ids(tokenizer)
    num_proc = get(cfg, "data.num_proc") or max(1, (os.cpu_count() or 2) - 1)
    seed = int(get(cfg, "train.seed", 3407))
    global_batch = int(get(cfg, "train.per_device_train_batch_size", 1)) * int(
        get(cfg, "train.gradient_accumulation_steps", 1)
    )
    out_dir = Path(get(cfg, "data.prepared_dir"))
    out_dir.mkdir(parents=True, exist_ok=True)

    train_files = list(get(cfg, "data.train_files"))
    holdout = int(get(cfg, "data.holdout_per_mille", 0))
    max_train_docs = get(cfg, "data.max_train_docs")
    max_eval_docs = get(cfg, "data.max_eval_docs")

    report = {"config": args.config, "tokenizer": tok_name, "max_seq_length": max_len,
              "global_batch_seqs": global_batch, "splits": {}}
    report["splits"]["train"] = build_split(
        "train",
        dict(paths=train_files, holdout=holdout, want_holdout=False if holdout else None, max_docs=max_train_docs),
        tokenizer, max_len, newline_ids, num_proc, out_dir, seed, global_batch,
    )
    if holdout:
        report["splits"]["eval_heldout"] = build_split(
            "eval_heldout",
            dict(paths=train_files, holdout=holdout, want_holdout=True, max_docs=max_eval_docs),
            tokenizer, max_len, newline_ids, num_proc, out_dir, seed, global_batch,
        )
    for name, path in (get(cfg, "data.eval_files") or {}).items():
        report["splits"][f"eval_{name}"] = build_split(
            f"eval_{name}",
            dict(paths=[path], holdout=0, want_holdout=None, max_docs=max_eval_docs),
            tokenizer, max_len, newline_ids, num_proc, out_dir, seed, global_batch,
        )

    (out_dir / "stats.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for split, s in report["splits"].items():
        print(f"{split:>14}: {s['chunks']:>9,} chunks {s['tokens']:>13,} tokens "
              f"(~{s.get('est_steps_per_epoch')} steps/epoch)")
    print(f"wrote {out_dir}/stats.json")


if __name__ == "__main__":
    main()
