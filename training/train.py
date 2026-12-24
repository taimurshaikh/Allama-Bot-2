"""QLoRA training: plain next-token loss on every token of packed raw text.

    python -m training.train --config configs/sft_poetry.yaml
    python -m training.train --config configs/sft_poetry.yaml --resume   # after an interruption

Run ``training.prepare_data`` with the same config first. The same code would
run a continued-pretraining stage (only data, LoRA settings and learning rate
differ, and all live in the config); CPT is not part of the current plan.

Backends:
  * ``unsloth`` (default on GPU): Unsloth's fused kernels, ~2x faster and
    lighter than plain PEFT. Uses UnslothTrainer for the separate embedding LR.
  * ``hf``: plain transformers + PEFT + TRL. Used for CPU tests and as a
    fallback if Unsloth breaks; same data, same hyperparameters.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from training.config import get, load_config

# Keys in the ``train`` block that are ours rather than TrainingArguments fields.
_CUSTOM_TRAIN_KEYS = {"embedding_learning_rate", "max_eval_chunks"}


def pick_backend(cfg: dict) -> str:
    backend = get(cfg, "backend")
    if backend:
        return backend
    try:
        import torch

        return "unsloth" if torch.cuda.is_available() else "hf"
    except ImportError:
        return "hf"


def embedding_param_groups(model, lr: float, embedding_lr: float, weight_decay: float) -> list[dict]:
    """Split trainable params into LoRA params and full embed/lm_head params.

    Embedding and head matrices are trained in full (PEFT ``modules_to_save``),
    so they get a lower LR and no weight decay.
    """
    emb, other_decay, other_no_decay = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "embed_tokens" in name or "lm_head" in name:
            emb.append(param)
        elif param.ndim < 2 or "bias" in name:
            other_no_decay.append(param)
        else:
            other_decay.append(param)
    groups = [
        {"params": other_decay, "lr": lr, "weight_decay": weight_decay},
        {"params": other_no_decay, "lr": lr, "weight_decay": 0.0},
        {"params": emb, "lr": embedding_lr, "weight_decay": 0.0},
    ]
    return [g for g in groups if g["params"]]


def load_unsloth(cfg: dict):
    # FastModel handles text-only and multimodal checkpoints (Gemma 3/4 and Qwen3.5
    # ship as image-text models); only the language layers get adapters.
    from unsloth import FastModel  # must be imported before transformers/trl

    model, tokenizer = FastModel.from_pretrained(
        model_name=get(cfg, "model.name"),
        max_seq_length=int(get(cfg, "model.max_seq_length", 2048)),
        load_in_4bit=bool(get(cfg, "model.load_in_4bit", True)),
        full_finetuning=False,
        dtype=None,
    )
    tokenizer = getattr(tokenizer, "tokenizer", tokenizer)  # a processor wraps the text tokenizer
    targets = list(get(cfg, "lora.target_modules"))
    if get(cfg, "lora.train_embeddings", False):
        targets += ["embed_tokens", "lm_head"]
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=int(get(cfg, "lora.r")),
        lora_alpha=int(get(cfg, "lora.alpha")),
        lora_dropout=float(get(cfg, "lora.dropout", 0.0)),
        target_modules=targets,
        use_rslora=bool(get(cfg, "lora.use_rslora", False)),
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=int(get(cfg, "train.seed", 3407)),
    )
    return model, tokenizer


def load_hf(cfg: dict):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cuda = torch.cuda.is_available()
    kwargs = {"dtype": torch.bfloat16 if cuda else torch.float32}
    quantized = cuda and bool(get(cfg, "model.load_in_4bit", True))
    if quantized:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    if get(cfg, "model.attn_implementation"):
        kwargs["attn_implementation"] = get(cfg, "model.attn_implementation")
    name = get(cfg, "model.name")
    try:
        model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    except ValueError:  # multimodal checkpoint (Gemma 3/4): open it via the image-text class
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(name, **kwargs)
    tokenizer = AutoTokenizer.from_pretrained(get(cfg, "model.tokenizer") or name)
    if quantized:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(
        r=int(get(cfg, "lora.r")),
        lora_alpha=int(get(cfg, "lora.alpha")),
        lora_dropout=float(get(cfg, "lora.dropout", 0.0)),
        target_modules=list(get(cfg, "lora.target_modules")),
        modules_to_save=["embed_tokens", "lm_head"] if get(cfg, "lora.train_embeddings", False) else None,
        use_rslora=bool(get(cfg, "lora.use_rslora", False)),
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora), tokenizer


def load_datasets(cfg: dict):
    from datasets import load_from_disk

    root = Path(get(cfg, "data.prepared_dir"))
    if not (root / "train").exists():
        raise SystemExit(f"{root}/train not found: run `python -m training.prepare_data --config ...` first")
    train = load_from_disk(str(root / "train")).select_columns(["input_ids"])
    cap = get(cfg, "train.max_eval_chunks")
    evals = {}
    for path in sorted(root.glob("eval_*")):
        ds = load_from_disk(str(path)).select_columns(["input_ids"])
        if cap:
            ds = ds.select(range(min(int(cap), len(ds))))
        evals[path.name.removeprefix("eval_")] = ds
    return train, evals


def training_kwargs(cfg: dict, cuda: bool, bf16: bool) -> dict:
    kw = {k: v for k, v in (get(cfg, "train") or {}).items() if k not in _CUSTOM_TRAIN_KEYS}
    kw.update(
        output_dir=get(cfg, "output_dir"),
        max_length=int(get(cfg, "model.max_seq_length", 2048)),
        packing_strategy="bfd",     # chunks already fit, so BFD never truncates
        bf16=bf16,
        fp16=cuda and not bf16,
        shuffle_dataset=False,      # prepare_data already shuffled with the seed
    )
    kw.setdefault("packing", True)
    if not cuda:
        kw["padding_free"] = False  # needs FlashAttention/Unsloth kernels
        kw["optim"] = "adamw_torch" if str(kw.get("optim", "")).endswith("8bit") else kw.get("optim", "adamw_torch")
    for key in ("learning_rate", "warmup_steps", "weight_decay", "max_grad_norm"):
        if key in kw:
            kw[key] = float(kw[key])
    return kw


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true", help="resume from the last checkpoint in output_dir (starts fresh if there is none)")
    ap.add_argument("overrides", nargs="*", help="dotted key=value overrides")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    backend = pick_backend(cfg)
    print(f"stage={get(cfg, 'stage')} backend={backend} model={get(cfg, 'model.name')}")

    model, tokenizer = load_unsloth(cfg) if backend == "unsloth" else load_hf(cfg)

    import torch

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    train_ds, eval_ds = load_datasets(cfg)
    kw = training_kwargs(cfg, cuda, bf16)
    if not eval_ds:
        kw["eval_strategy"] = "no"
        kw.pop("load_best_model_at_end", None)
    emb_lr = get(cfg, "train.embedding_learning_rate")
    emb_lr = float(emb_lr) if emb_lr is not None and get(cfg, "lora.train_embeddings", False) else None

    if backend == "unsloth":
        from unsloth import UnslothTrainer, UnslothTrainingArguments

        targs = UnslothTrainingArguments(embedding_learning_rate=emb_lr, **kw)
        trainer_cls = UnslothTrainer
    else:
        from trl import SFTConfig, SFTTrainer

        targs = SFTConfig(**kw)

        class EmbeddingLRTrainer(SFTTrainer):
            def create_optimizer(self, model=None):
                if emb_lr is None or self.optimizer is not None:
                    return super().create_optimizer()
                opt_cls, opt_kwargs = SFTTrainer.get_optimizer_cls_and_kwargs(self.args)
                opt_kwargs.pop("lr", None)
                groups = embedding_param_groups(self.model, self.args.learning_rate, emb_lr, self.args.weight_decay)
                self.optimizer = opt_cls(groups, **opt_kwargs)
                return self.optimizer

        trainer_cls = EmbeddingLRTrainer

    trainer = trainer_cls(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds or None,
        args=targs,
    )
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()

    t0 = time.time()
    resume_from = None
    if args.resume:
        from transformers.trainer_utils import get_last_checkpoint

        out_dir = Path(get(cfg, "output_dir"))
        resume_from = get_last_checkpoint(str(out_dir)) if out_dir.is_dir() else None
        print(f"resuming from {resume_from}" if resume_from else "no checkpoint found, starting fresh")
    result = trainer.train(resume_from_checkpoint=resume_from)
    elapsed = time.time() - t0

    out = Path(get(cfg, "output_dir"))
    adapter_dir = out / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    steps = trainer.state.global_step
    tokens = steps * targs.per_device_train_batch_size * targs.gradient_accumulation_steps * kw["max_length"]
    summary = {
        "config": args.config,
        "backend": backend,
        "global_steps": steps,
        "approx_tokens_seen": tokens,
        "wall_seconds": round(elapsed, 1),
        "approx_tokens_per_second": round(tokens / elapsed, 1) if elapsed else None,
        "train_metrics": result.metrics,
        "final_eval": trainer.evaluate() if eval_ds else {},
        "best_checkpoint": trainer.state.best_model_checkpoint,
    }
    for k, v in list(summary["final_eval"].items()):
        if k.endswith("_loss"):
            summary["final_eval"][k.replace("_loss", "_ppl")] = round(math.exp(v), 3)
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
