"""Autoregressive sampling from a trained CharLSTM checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from dataset import (  # noqa: E402
    BOS,
    EOS,
    PAD,
    decode_ids,
    invert_vocab,
    load_vocab,
    tokenize_poem,
)
from model import CharLSTM  # noqa: E402


def resolve_device(requested: str = "auto") -> torch.device:
    """Pick MPS (Apple GPU) → CUDA → CPU unless overridden."""
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def sample_poem(
    model: CharLSTM,
    vocab: Dict[str, int],
    *,
    device: torch.device,
    max_new_tokens: int = 600,
    temperature: float = 0.8,
    top_k: Optional[int] = 40,
    prefix: str = "",
) -> str:
    """Sample one poem starting from ``<BOS>`` (optional character prefix).

    Args:
        model: Trained CharLSTM in eval mode.
        vocab: Token → id map used at training time.
        device: Torch device.
        max_new_tokens: Cap on generated tokens after the prompt.
        temperature: Softmax temperature (lower = greedier).
        top_k: If set, restrict sampling to top-k logits.
        prefix: Optional Urdu text to condition on (still free-range after).

    Returns:
        Decoded poem text (BOS/EOS stripped).
    """
    model.eval()
    id_to_token = invert_vocab(vocab)
    bos_id = vocab[BOS]
    eos_id = vocab[EOS]
    pad_id = vocab[PAD]

    if prefix:
        # Prefix is poem body only; still start from BOS for boundary learning.
        prompt_tokens = tokenize_poem(prefix)[:-1]  # drop trailing EOS
    else:
        prompt_tokens = [BOS]

    ids: List[int] = [vocab.get(t, pad_id) for t in prompt_tokens]
    hidden = model.init_hidden(batch_size=1, device=device)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    logits, hidden = model(x, hidden)
    next_logits = logits[0, -1]

    for _ in range(max_new_tokens):
        logits_step = next_logits / max(temperature, 1e-6)
        if top_k is not None and top_k > 0:
            k = min(top_k, logits_step.size(-1))
            values, indices = torch.topk(logits_step, k)
            masked = torch.full_like(logits_step, float("-inf"))
            masked.scatter_(0, indices, values)
            logits_step = masked
        probs = F.softmax(logits_step, dim=-1)
        next_id = int(torch.multinomial(probs, num_samples=1).item())
        ids.append(next_id)
        if next_id == eos_id:
            break
        x = torch.tensor([[next_id]], dtype=torch.long, device=device)
        logits, hidden = model(x, hidden)
        next_logits = logits[0, -1]

    # Drop leading BOS for decode_ids (it already skips specials).
    start = 1 if ids and ids[0] == bos_id else 0
    return decode_ids(ids[start:], id_to_token)


def load_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[CharLSTM, Dict[str, int], dict]:
    """Load model + vocab from a training checkpoint directory or ``.pt`` file."""
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.is_dir():
        ckpt_file = checkpoint_path / "best.pt"
        vocab_path = checkpoint_path / "vocab.json"
    else:
        ckpt_file = checkpoint_path
        vocab_path = checkpoint_path.parent / "vocab.json"

    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
    vocab = load_vocab(vocab_path) if vocab_path.exists() else ckpt["vocab"]

    cfg = ckpt["model_config"]
    model = CharLSTM(
        vocab_size=len(vocab),
        embedding_dim=cfg["embedding_dim"],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
        pad_id=vocab[PAD],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, vocab, ckpt


def parse_args() -> argparse.Namespace:
    """CLI for standalone generation."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Run dir (containing best.pt + vocab.json) or path to .pt",
    )
    p.add_argument("--n-samples", type=int, default=5)
    p.add_argument("--max-new-tokens", type=int, default=600)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument(
        "--prefix",
        type=str,
        default="",
        help="Optional character prefix to continue from",
    )
    p.add_argument(
        "--device",
        type=str,
        default="auto",
        help="auto | mps | cpu | cuda",
    )
    p.add_argument(
        "--out",
        type=str,
        default="",
        help="Optional file to append samples to",
    )
    return p.parse_args()


def main() -> None:
    """Generate n free-range ghazal samples from a checkpoint."""
    args = parse_args()
    device = resolve_device(args.device)
    model, vocab, ckpt = load_checkpoint(args.checkpoint, device)

    print(f"device={device}  epoch={ckpt.get('epoch')}  "
          f"val_loss={ckpt.get('val_loss', float('nan')):.4f}")
    print("-" * 60)

    samples: List[str] = []
    for i in range(args.n_samples):
        text = sample_poem(
            model,
            vocab,
            device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k if args.top_k > 0 else None,
            prefix=args.prefix,
        )
        samples.append(text)
        print(f"\n===== sample {i + 1} =====\n{text}\n")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "a", encoding="utf-8") as f:
            for i, text in enumerate(samples, start=1):
                f.write(f"\n===== sample {i} =====\n{text}\n")
        print(f"appended {len(samples)} samples → {out_path}")


if __name__ == "__main__":
    main()
