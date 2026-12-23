"""Load, normalize, vocab-build, and window the Rekhta ghazal corpus for CharLSTM."""

from __future__ import annotations

import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from torch.utils.data import Dataset

# Cleaning package uses local imports (`from config import ...`).
_CLEANING_DIR = Path(__file__).resolve().parents[2] / "data" / "cleaning"
if str(_CLEANING_DIR) not in sys.path:
    sys.path.insert(0, str(_CLEANING_DIR))

from config import NormalizeConfig  # noqa: E402
from normalize_text import normalize_document  # noqa: E402

PAD = "<PAD>"
BOS = "<BOS>"
EOS = "<EOS>"
SPECIAL_TOKENS = (PAD, BOS, EOS)


def load_ghazal_texts(jsonl_path: str | Path) -> List[str]:
    """Load poem ``text`` fields from a Rekhta-style JSONL file.

    Args:
        jsonl_path: Path to ``ghazals_rekhta.jsonl``.

    Returns:
        List of raw poem strings (poet/form discarded).
    """
    texts: List[str] = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            text = record.get("text")
            if text:
                texts.append(text)
    return texts


def normalize_poems(
    texts: Sequence[str],
    *,
    normalize_cfg: NormalizeConfig | None = None,
) -> List[str]:
    """Normalize poems with the canonical poetry settings (keep diacritics).

    Args:
        texts: Raw poem texts.
        normalize_cfg: Optional config; defaults match ``pipeline.yaml``.

    Returns:
        Normalized poem strings (no BOS/EOS yet).
    """
    cfg = normalize_cfg or NormalizeConfig()
    return [
        normalize_document(text, cfg, strip_diacritics=False)
        for text in texts
    ]


def tokenize_poem(normalized: str) -> List[str]:
    """Wrap a normalized poem as ``[<BOS>, *chars, <EOS>]``.

    Special markers are atomic tokens; poem body is character-level.
    """
    return [BOS, *list(normalized), EOS]


def build_vocab(normalized_poems: Sequence[str]) -> Dict[str, int]:
    """Build char→id vocab from normalized poem bodies plus specials.

    Args:
        normalized_poems: Poems *without* BOS/EOS wrappers.

    Returns:
        Token → integer id mapping. ``<PAD>=0``, ``<BOS>=1``, ``<EOS>=2``.
    """
    chars = sorted({ch for poem in normalized_poems for ch in poem})
    return {tok: i for i, tok in enumerate([*SPECIAL_TOKENS, *chars])}


def encode_tokens(tokens: Sequence[str], vocab: Dict[str, int]) -> List[int]:
    """Map tokens to ids. Unknown characters fall back to ``<PAD>``."""
    pad_id = vocab[PAD]
    return [vocab.get(tok, pad_id) for tok in tokens]


def decode_ids(ids: Sequence[int], id_to_token: Dict[int, str]) -> str:
    """Decode id sequence to text, dropping ``<PAD>`` and boundary markers."""
    parts: List[str] = []
    for i in ids:
        tok = id_to_token[i]
        if tok in SPECIAL_TOKENS:
            if tok == EOS:
                break
            continue
        parts.append(tok)
    return "".join(parts)


def create_windows(
    token_id_seqs: Sequence[Sequence[int]],
    window_size: int,
    pad_id: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Chunk each poem into non-overlapping next-char LM windows.

    Args:
        token_id_seqs: Encoded poems (including BOS/EOS).
        window_size: Fixed input/target length.
        pad_id: Padding id for short final windows.

    Returns:
        ``(inputs, targets)`` long tensors of shape ``(n_windows, window_size)``.
    """
    input_windows: List[List[int]] = []
    target_windows: List[List[int]] = []

    for ids in token_id_seqs:
        if len(ids) < 2:
            continue
        # Cover prediction positions 0..len-2 with non-overlapping chunks.
        for start in range(0, len(ids) - 1, window_size):
            inp = list(ids[start : start + window_size])
            tgt = list(ids[start + 1 : start + window_size + 1])
            if len(inp) < window_size:
                inp.extend([pad_id] * (window_size - len(inp)))
            if len(tgt) < window_size:
                tgt.extend([pad_id] * (window_size - len(tgt)))
            input_windows.append(inp)
            target_windows.append(tgt)

    if not input_windows:
        empty = torch.empty((0, window_size), dtype=torch.long)
        return empty, empty.clone()

    return (
        torch.tensor(input_windows, dtype=torch.long),
        torch.tensor(target_windows, dtype=torch.long),
    )


def split_poems(
    poems: Sequence[str],
    *,
    val_fraction: float = 0.1,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """Poem-level shuffle split so no ghazal leaks across train/val windows."""
    poems_list = list(poems)
    rng = random.Random(seed)
    rng.shuffle(poems_list)
    n_val = max(1, int(round(len(poems_list) * val_fraction)))
    n_val = min(n_val, len(poems_list) - 1)
    val = poems_list[:n_val]
    train = poems_list[n_val:]
    return train, val


def save_vocab(vocab: Dict[str, int], path: str | Path) -> None:
    """Write ``char → id`` mapping as UTF-8 JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)


def load_vocab(path: str | Path) -> Dict[str, int]:
    """Load a previously saved vocab JSON."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return {str(k): int(v) for k, v in raw.items()}


def invert_vocab(vocab: Dict[str, int]) -> Dict[int, str]:
    """Build id → token map."""
    return {i: tok for tok, i in vocab.items()}


class PoetryWindowDataset(Dataset):
    """Simple tensor-backed window dataset for next-character LM training."""

    def __init__(self, inputs: torch.Tensor, targets: torch.Tensor) -> None:
        if inputs.shape != targets.shape:
            raise ValueError("inputs and targets must share the same shape")
        self.inputs = inputs
        self.targets = targets

    def __len__(self) -> int:
        return int(self.inputs.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[idx], self.targets[idx]


@dataclass(frozen=True)
class PreparedData:
    """Bundle of tensors and metadata needed by the training loop."""

    train_dataset: PoetryWindowDataset
    val_dataset: PoetryWindowDataset
    vocab: Dict[str, int]
    n_train_poems: int
    n_val_poems: int
    n_chars_train: int
    n_chars_val: int


def prepare_datasets(
    jsonl_path: str | Path,
    *,
    window_size: int = 256,
    val_fraction: float = 0.1,
    seed: int = 42,
) -> PreparedData:
    """End-to-end: load → normalize → split → vocab → window.

    Args:
        jsonl_path: Path to ``ghazals_rekhta.jsonl``.
        window_size: LM window length in characters/tokens.
        val_fraction: Fraction of *poems* held out for validation.
        seed: Split RNG seed.

    Returns:
        :class:`PreparedData` ready for DataLoaders.
    """
    raw = load_ghazal_texts(jsonl_path)
    normalized = normalize_poems(raw)
    train_poems, val_poems = split_poems(
        normalized, val_fraction=val_fraction, seed=seed
    )

    # Vocab from the full corpus so val characters are never OOV.
    vocab = build_vocab(normalized)
    pad_id = vocab[PAD]

    def _encode_poems(poems: Sequence[str]) -> List[List[int]]:
        return [encode_tokens(tokenize_poem(p), vocab) for p in poems]

    train_inputs, train_targets = create_windows(
        _encode_poems(train_poems), window_size, pad_id
    )
    val_inputs, val_targets = create_windows(
        _encode_poems(val_poems), window_size, pad_id
    )

    return PreparedData(
        train_dataset=PoetryWindowDataset(train_inputs, train_targets),
        val_dataset=PoetryWindowDataset(val_inputs, val_targets),
        vocab=vocab,
        n_train_poems=len(train_poems),
        n_val_poems=len(val_poems),
        n_chars_train=sum(len(p) for p in train_poems),
        n_chars_val=sum(len(p) for p in val_poems),
    )
