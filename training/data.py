"""Tokenize and chunk documents for completion-style training.

Both stages train a plain causal LM on raw text: no chat template, no prompt
masking. Every document becomes::

    <|begin_of_text|> text <|end_of_text|>

so at inference time an empty prompt (BOS only) means "start a new poem" and
the model can end a poem by emitting EOS.

A document longer than ``max_len`` is split into chunks of at most ``max_len``
tokens, preferring to cut right after a newline token so a chunk never starts
mid-misra. Only the first chunk keeps the BOS and only the last keeps the EOS,
so the model never sees a fake poem start or end.

Chunks are not packed here. The trainer (TRL ``packing_strategy="bfd"``) packs
whole chunks into ``max_len`` rows and records each chunk's length, which lets
Unsloth/FlashAttention mask attention per document. Because every chunk already
fits, BFD never truncates anything.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path


def newline_token_ids(tokenizer) -> set[int]:
    """Ids of vocabulary tokens that are pure whitespace containing a newline."""
    ids = set()
    for token_id in range(len(tokenizer)):
        piece = tokenizer.decode([token_id])
        if "\n" in piece and piece.strip() == "":
            ids.add(token_id)
    return ids


def split_ids(
    ids: Sequence[int],
    max_len: int,
    bos_id: int | None,
    eos_id: int | None,
    newline_ids: set[int],
    min_chunk_frac: float = 0.5,
) -> list[list[int]]:
    """Wrap ``ids`` in BOS/EOS and cut into chunks of at most ``max_len`` tokens.

    A cut goes right after the last newline token inside the window, unless that
    would leave a chunk shorter than ``min_chunk_frac * max_len``; then it is a
    hard cut at ``max_len``.
    """
    if max_len < 2:
        raise ValueError("max_len must be at least 2")
    full = ([bos_id] if bos_id is not None else []) + list(ids) + ([eos_id] if eos_id is not None else [])
    chunks: list[list[int]] = []
    start = 0
    min_len = max(1, int(max_len * min_chunk_frac))
    while len(full) - start > max_len:
        end = start + max_len
        cut = end
        for pos in range(end, start + min_len - 1, -1):
            if full[pos - 1] in newline_ids:
                cut = pos
                break
        chunks.append(full[start:cut])
        start = cut
    chunks.append(full[start:])
    return chunks


def in_holdout(text: str, per_mille: int, salt: str = "cpt-holdout") -> bool:
    """Deterministic ~per_mille/1000 sample keyed on the text."""
    if per_mille <= 0:
        return False
    digest = hashlib.sha1((salt + "\x00" + text).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 1000 < per_mille


def iter_jsonl(paths: Iterable[str | Path]) -> Iterator[dict]:
    """Yield records from .jsonl or .jsonl.gz files in order."""
    for path in paths:
        path = Path(path)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)


def chunk_stats(lengths: Sequence[int], max_len: int, global_batch_seqs: int) -> dict:
    """Summary stats and a step estimate for a list of chunk lengths."""
    if not lengths:
        return {"chunks": 0, "tokens": 0}
    ordered = sorted(lengths)
    tokens = sum(ordered)

    def pct(p: float) -> int:
        return ordered[min(len(ordered) - 1, int(p * len(ordered)))]

    # BFD on many short documents fills rows almost completely; 2% slack is a
    # conservative allowance for the tail.
    est_rows = math.ceil(tokens / (max_len * 0.98))
    return {
        "chunks": len(ordered),
        "tokens": tokens,
        "mean_len": round(tokens / len(ordered), 1),
        "p50_len": pct(0.50),
        "p90_len": pct(0.90),
        "p99_len": pct(0.99),
        "max_len": ordered[-1],
        "full_length_chunks": sum(1 for n in ordered if n == max_len),
        "est_packed_rows": est_rows,
        "est_steps_per_epoch": math.ceil(est_rows / global_batch_seqs) if global_batch_seqs else None,
    }
