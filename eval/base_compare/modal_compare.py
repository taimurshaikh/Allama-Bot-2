"""Zero-shot comparison of candidate base models on Modal.

    modal run --detach eval/base_compare/modal_compare.py --step download   # CPU, weights -> volume
    modal run --detach eval/base_compare/modal_compare.py --step score      # GPU, after downloads finish
    modal run --detach eval/base_compare/modal_compare.py --step score --only gemma-4-12b

Needs the Modal volume ``allama-bot`` with the poetry eval split at
``/data/poetry_final/eval.jsonl.gz``. For each model it (1) downloads the
weights to the volume on a cheap CPU container, then (2) on one GPU scores the
eval poems in bf16 and samples a few completions. Results land in
``/results/base_compare/<label>.json`` on the volume.

Scoring: every poem is cut at a line break to at most 2,000 characters, so no
tokenizer has to truncate and all models score the exact same text. Each poem is
``<doc-start> poem <doc-end>``. Bits per character = total NLL in bits over all
predicted tokens (including the end marker) / (characters + 1 per poem). That
number does not depend on the tokenizer, so models compare fairly.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import BY_LABEL, CANDIDATES  # noqa: E402

app = modal.App("allama-base-compare")
vol = modal.Volume.from_name("allama-bot", create_if_missing=True)
HF_CACHE = "/vol/hf"

# Base image built once on Modal (python:3.12-slim + build-essential, torch 2.9.1, transformers
# 5.27.1, flash-linear-attention for Qwen3.5's linear-attention layers).
IMAGE_ID = os.environ.get("ALLAMA_EVAL_IMAGE", "im-fx41iQ2GkixreAEbb4VzB4")
image = modal.Image.from_id(IMAGE_ID).add_local_python_source("models")
os.environ.update({"HF_HOME": HF_CACHE, "HF_XET_HIGH_PERFORMANCE": "1", "TOKENIZERS_PARALLELISM": "false",
                   "USE_HUB_KERNELS": "NO"})  # no runtime kernel downloads from the Hub

SAMPLE_PROMPTS = [
    "",  # empty prompt: write a poem from scratch
    "دل ناداں تجھے ہوا کیا ہے\n",
    "ہزاروں خواہشیں ایسی کہ ہر خواہش پہ دم نکلے\n",
    "کچھ اس ادا سے آج وہ پہلو نشیں رہے\n",
    "رات یوں دل میں تری کھوئی ہوئی یاد آئی\n",
]


@app.function(image=image, volumes={"/vol": vol}, cpu=4, memory=8192, timeout=3600, restrict_modal_access=True)
def download(repo: str) -> str:
    from huggingface_hub import snapshot_download

    t = time.time()
    path = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"])
    vol.commit()
    return f"{repo} in {time.time() - t:.0f}s -> {path}"


def load_model(repo: str, moe: bool = False):
    import torch
    import transformers as T

    kw = dict(dtype=torch.bfloat16, device_map="auto")
    if moe:  # transformers 5.27's auto expert kernel picker breaks on torch 2.9; plain loop is fine here
        kw["experts_implementation"] = "eager"
    errors = []
    for cls in (T.AutoModelForCausalLM, getattr(T, "AutoModelForImageTextToText", None),
                getattr(T, "AutoModelForMultimodalLM", None)):
        if cls is None:
            continue
        try:
            return cls.from_pretrained(repo, **kw)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{cls.__name__}: {e!r}"[:400])
    raise RuntimeError("\n".join(errors))


def doc_markers(tok):
    """Token ids that start and end a document, as the model saw in pretraining."""
    start = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    return start, tok.eos_token_id


def cut(text: str, max_chars: int = 2000) -> str:
    if len(text) <= max_chars:
        return text
    head = text[:max_chars]
    return head[: head.rfind("\n")] if "\n" in head else head


@app.function(image=image, volumes={"/vol": vol}, gpu="A100-80GB", timeout=3600, restrict_modal_access=True)
def score(label: str, max_docs: int = 0) -> dict:
    import torch
    from transformers import AutoTokenizer

    _, repo, total_b, active_b = BY_LABEL[label]
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(repo)
    model = load_model(repo, moe=active_b < total_b).eval()
    load_s = time.time() - t0

    with open("/vol/data/poetry_final/eval.jsonl.gz", "rb") as f:
        import gzip
        rows = [json.loads(line) for line in gzip.decompress(f.read()).decode().splitlines() if line.strip()]
    if max_docs:
        rows = rows[:max_docs]
    bos, eos = doc_markers(tok)

    by_form: dict[str, list[float]] = {}
    tot_nll = tot_chars = tot_tok = 0.0
    seqs = []
    for r in rows:
        text = cut(r["text"])
        ids = [bos] + tok(text, add_special_tokens=False)["input_ids"] + [eos]
        seqs.append((ids, len(text) + 1, r.get("form", "?")))
    seqs.sort(key=lambda s: len(s[0]))  # length-bucketed batches, less padding
    budget = 32_768 if total_b < 20 else 8_192  # tokens per batch (262K-vocab logits are big)
    t1 = time.time()
    i = 0
    while i < len(seqs):
        j = i
        while j < len(seqs) and (j - i + 1) * len(seqs[j][0]) <= budget:
            j += 1
        j = max(j, i + 1)
        batch = seqs[i:j]
        width = max(len(s[0]) for s in batch)
        ids = torch.full((len(batch), width), eos, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for k, (s, _, _) in enumerate(batch):
            ids[k, : len(s)] = torch.tensor(s)
            mask[k, : len(s)] = 1
        with torch.no_grad():
            logits = model(input_ids=ids.to(model.device), attention_mask=mask.to(model.device)).logits
            for k, (s, nchar, form) in enumerate(batch):
                n = len(s) - 1
                nll = float(torch.nn.functional.cross_entropy(
                    logits[k, :n].float(), ids[k, 1 : n + 1].to(logits.device), reduction="sum"))
                tot_nll += nll
                tot_chars += nchar
                tot_tok += n
                f = by_form.setdefault(form, [0.0, 0.0])
                f[0] += nll
                f[1] += nchar
        del logits
        i = j
    score_s = time.time() - t1
    ln2 = 0.6931471805599453

    # Samples: identical settings and seeds for every model.
    tok.padding_side = "left"
    samples = []
    for p in SAMPLE_PROMPTS:
        enc = [bos] + tok(p, add_special_tokens=False)["input_ids"]
        inp = torch.tensor([enc] * 2).to(model.device)
        torch.manual_seed(1234)
        with torch.no_grad():
            out = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), do_sample=True,
                                 temperature=0.8, top_p=0.95, max_new_tokens=160, pad_token_id=eos, eos_token_id=eos)
        for row in out:
            samples.append({"prompt": p, "completion": tok.decode(row[len(enc):], skip_special_tokens=True)})

    res = {
        "label": label, "repo": repo, "params_b": total_b, "active_b": active_b, "docs": len(seqs),
        "bits_per_char": tot_nll / ln2 / tot_chars,
        "nll_per_token": tot_nll / tot_tok, "tokens_per_char": tot_tok / tot_chars,
        "bits_per_char_by_form": {k: v[0] / ln2 / v[1] for k, v in by_form.items()},
        "chars_by_form": {k: v[1] for k, v in by_form.items()},
        "load_s": load_s, "score_s": score_s, "gpu": torch.cuda.get_device_name(),
        "peak_mem_gb": sum(torch.cuda.max_memory_allocated(d) for d in range(torch.cuda.device_count())) / 1e9, "samples": samples,
    }
    os.makedirs("/vol/results/base_compare", exist_ok=True)
    Path(f"/vol/results/base_compare/{label}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    vol.commit()
    return {k: v for k, v in res.items() if k != "samples"}


@app.local_entrypoint()
def main(step: str = "score", only: str = "", max_docs: int = 0):
    """step=download: fetch weights to the volume (CPU). step=score: GPU scoring.

    Functions run with restrict_modal_access, so they cannot call each other;
    run the two steps one after the other instead. Both spawn and return.
    """
    labels = only.split(",") if only else [c[0] for c in CANDIDATES]
    for label in labels:
        if step == "download":
            call = download.spawn(BY_LABEL[label][1])
        else:  # models over 20B params do not fit one 80GB GPU in bf16 with room for activations
            fn = score.with_options(gpu="A100-80GB:2") if BY_LABEL[label][2] > 20 else score
            call = fn.spawn(label, max_docs)
        print(step, label, call.object_id)
