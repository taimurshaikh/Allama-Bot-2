"""Candidate base checkpoints for the Urdu poetry model (pretrained, not instruct).

Ungated mirrors are used where the official repo is gated (same weights and
tokenizer). Sizes are total parameters; "active" is per token for MoE models.
"""

CANDIDATES = [
    # label,                 HF repo,                         total B, active B
    ("llama-3.1-8b",         "unsloth/Meta-Llama-3.1-8B",       8.0,  8.0),
    ("gemma-3-12b-pt",       "unsloth/gemma-3-12b-pt",         12.2, 12.2),
    ("gemma-3-27b-pt",       "unsloth/gemma-3-27b-pt",         27.4, 27.4),
    ("gemma-4-e4b",          "google/gemma-4-E4B",              8.0,  4.0),
    ("gemma-4-12b",          "google/gemma-4-12B",             12.0, 12.0),
    ("gemma-4-26b-a4b",      "google/gemma-4-26B-A4B",         25.8,  4.0),
    ("gemma-4-31b",          "google/gemma-4-31B",             31.3, 31.3),
    ("qwen3-14b-base",       "Qwen/Qwen3-14B-Base",            14.8, 14.8),
    ("qwen3.5-9b-base",      "Qwen/Qwen3.5-9B-Base",            9.7,  9.7),
    ("qwen3.5-35b-a3b-base", "Qwen/Qwen3.5-35B-A3B-Base",      36.0,  3.0),
]

BY_LABEL = {c[0]: c for c in CANDIDATES}
