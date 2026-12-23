"""Train the v0 CharLSTM Urdu poetry baseline (MPS-first on Apple Silicon)."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from dataset import PAD, PreparedData, prepare_datasets, save_vocab  # noqa: E402
from generate import resolve_device, sample_poem  # noqa: E402
from model import CharLSTM  # noqa: E402


def set_seed(seed: int) -> None:
    """Seed Python, NumPy-free random, and Torch (CPU + MPS/CUDA)."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_loaders(
    data: PreparedData,
    batch_size: int,
    device: torch.device,
) -> tuple[DataLoader, DataLoader]:
    """Create train/val loaders with Mac-friendly defaults."""
    # pin_memory/num_workers help CUDA; on MPS they add overhead or break.
    pin = device.type == "cuda"
    num_workers = 0 if device.type in {"mps", "cpu"} else 2
    train_loader = DataLoader(
        data.train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=pin,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        data.val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        pin_memory=pin,
        num_workers=num_workers,
    )
    return train_loader, val_loader


def run_epoch(
    model: CharLSTM,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    optimizer: Optional[torch.optim.Optimizer] = None,
    grad_clip: float = 5.0,
) -> float:
    """One train (optimizer set) or eval (optimizer None) pass; returns mean CE."""
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_tokens = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits, _ = model(inputs)
            # (B, T, V) → (B*T, V); ignore pad positions in the target.
            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )

            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            # Weight by non-pad tokens so short padded windows don't dominate.
            n_tokens = int((targets != model.pad_id).sum().item())
            total_loss += float(loss.item()) * max(n_tokens, 1)
            total_tokens += max(n_tokens, 1)

    return total_loss / max(total_tokens, 1)


def save_checkpoint(
    path: Path,
    *,
    model: CharLSTM,
    vocab: Dict[str, int],
    args: argparse.Namespace,
    epoch: int,
    val_loss: float,
    best_val: float,
) -> None:
    """Persist weights + hyperparams needed to resume or generate."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "val_loss": val_loss,
        "best_val": best_val,
        "model_state_dict": model.state_dict(),
        "vocab": vocab,
        "model_config": {
            "embedding_dim": args.embedding_dim,
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
        },
        "train_args": vars(args),
    }
    torch.save(payload, path)


def parse_args() -> argparse.Namespace:
    """CLI defaults tuned for ~1.3k ghazals on Apple Silicon MPS."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data",
        type=str,
        default=str(_REPO_ROOT / "data/raw/poetry/ghazals_rekhta.jsonl"),
        help="Path to ghazals_rekhta.jsonl",
    )
    p.add_argument(
        "--run-dir",
        type=str,
        default=str(_REPO_ROOT / "scripts/lstm_poetry/runs/v0"),
        help="Directory for checkpoints, vocab, and sample logs",
    )
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--embedding-dim", type=int, default=128)
    p.add_argument("--hidden-size", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample-every", type=int, default=2)
    p.add_argument("--sample-temperature", type=float, default=0.8)
    p.add_argument("--sample-top-k", type=int, default=40)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def main() -> None:
    """Train with early stopping on val CE; keep best checkpoint + samples."""
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"device={device}")
    print(f"loading + windowing from {args.data} …")
    data = prepare_datasets(
        args.data,
        window_size=args.seq_len,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    save_vocab(data.vocab, run_dir / "vocab.json")
    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    print(
        f"poems train/val={data.n_train_poems}/{data.n_val_poems}  "
        f"chars train/val={data.n_chars_train}/{data.n_chars_val}  "
        f"vocab={len(data.vocab)}  "
        f"windows train/val="
        f"{len(data.train_dataset)}/{len(data.val_dataset)}"
    )

    train_loader, val_loader = build_loaders(data, args.batch_size, device)
    model = CharLSTM(
        vocab_size=len(data.vocab),
        embedding_dim=args.embedding_dim,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        pad_id=data.vocab[PAD],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable params={n_params:,}")

    criterion = nn.CrossEntropyLoss(ignore_index=data.vocab[PAD])
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    best_val = float("inf")
    stale = 0
    samples_path = run_dir / "samples_during_training.txt"

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_loss = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            grad_clip=args.grad_clip,
        )
        val_loss = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        elapsed = time.perf_counter() - t0
        lr = optimizer.param_groups[0]["lr"]
        train_ppl = math.exp(min(train_loss, 20))
        val_ppl = math.exp(min(val_loss, 20))
        print(
            f"epoch {epoch:03d}  "
            f"train_ce={train_loss:.4f} ppl={train_ppl:.1f}  "
            f"val_ce={val_loss:.4f} ppl={val_ppl:.1f}  "
            f"lr={lr:.2e}  {elapsed:.1f}s"
        )

        improved = val_loss < best_val - 1e-4
        if improved:
            best_val = val_loss
            stale = 0
            save_checkpoint(
                run_dir / "best.pt",
                model=model,
                vocab=data.vocab,
                args=args,
                epoch=epoch,
                val_loss=val_loss,
                best_val=best_val,
            )
            print(f"  ✓ saved best.pt (val_ce={best_val:.4f})")
        else:
            stale += 1

        save_checkpoint(
            run_dir / "last.pt",
            model=model,
            vocab=data.vocab,
            args=args,
            epoch=epoch,
            val_loss=val_loss,
            best_val=best_val,
        )

        if args.sample_every > 0 and epoch % args.sample_every == 0:
            text = sample_poem(
                model,
                data.vocab,
                device=device,
                max_new_tokens=400,
                temperature=args.sample_temperature,
                top_k=args.sample_top_k,
            )
            banner = f"\n===== epoch {epoch} val_ce={val_loss:.4f} =====\n"
            print(banner + text + "\n")
            with open(samples_path, "a", encoding="utf-8") as f:
                f.write(banner + text + "\n")

        if stale >= args.patience:
            print(
                f"early stop: no val improvement for {args.patience} epochs "
                f"(best={best_val:.4f})"
            )
            break

    print(f"done. best val_ce={best_val:.4f}  artifacts → {run_dir}")


if __name__ == "__main__":
    main()
