"""Tests for chunking, hold-out sampling, config loading and LR groups."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from training.config import load_config, set_dotted
from training.data import chunk_stats, in_holdout, split_ids

BOS, EOS, NL = 1, 2, 9


def test_short_doc_is_one_chunk_with_bos_and_eos():
    assert split_ids([5, 6, 7], 10, BOS, EOS, {NL}) == [[BOS, 5, 6, 7, EOS]]


def test_long_doc_cuts_after_newline_and_keeps_markers_at_ends():
    ids = [5, 5, NL, 6, 6, NL, 7, 7, 7, NL, 8, 8]
    chunks = split_ids(ids, 6, BOS, EOS, {NL})
    assert [BOS] + ids + [EOS] == [t for c in chunks for t in c]   # nothing lost or added
    assert all(len(c) <= 6 for c in chunks)
    assert chunks[0][0] == BOS and all(BOS not in c for c in chunks[1:])
    assert chunks[-1][-1] == EOS and all(EOS not in c for c in chunks[:-1])
    assert all(c[-1] == NL for c in chunks[:-1])                   # cut right after a newline


def test_hard_cut_when_no_newline_in_window():
    chunks = split_ids(list(range(10, 30)), 8, BOS, EOS, {NL})
    assert [len(c) for c in chunks] == [8, 8, 6]


def test_no_tiny_chunk_from_an_early_newline():
    ids = [NL] + [5] * 20
    chunks = split_ids(ids, 10, BOS, EOS, {NL})
    assert min(len(c) for c in chunks[:-1]) >= 5


def test_holdout_is_deterministic_and_about_the_right_size():
    texts = [f"doc {i}" for i in range(20000)]
    picked = [t for t in texts if in_holdout(t, 3)]
    assert picked == [t for t in texts if in_holdout(t, 3)]
    assert 30 <= len(picked) <= 95
    assert not any(in_holdout(t, 0) for t in texts[:100])


def test_chunk_stats_estimates_steps():
    s = chunk_stats([2048] * 64 + [100] * 10, 2048, 32)
    assert s["chunks"] == 74 and s["full_length_chunks"] == 64
    assert s["est_steps_per_epoch"] == 3


def test_config_extends_and_overrides(tmp_path):
    (tmp_path / "base.yaml").write_text("a: 1\ntrain: {lr: 1.0e-4, steps: 10}\n")
    (tmp_path / "child.yaml").write_text("extends: base.yaml\ntrain: {steps: 3}\n")
    cfg = load_config(tmp_path / "child.yaml", ["train.lr=2e-5", "new.key=true"])
    assert cfg == {"a": 1, "train": {"lr": 2e-5, "steps": 3}, "new": {"key": True}}
    with pytest.raises(ValueError):
        set_dotted(cfg, "no_equals_sign")


def test_repo_configs_load():
    root = Path(__file__).resolve().parents[2] / "configs"
    for name in ["sft_poetry.yaml", "smoke_sft.yaml"]:
        cfg = load_config(root / name)
        assert cfg["stage"] == "sft"
        assert cfg["model"]["max_seq_length"] == 2048
        assert "llama" not in cfg["model"]["name"].lower()
    smoke = load_config(root / "smoke_sft.yaml")
    assert smoke["model"] == load_config(root / "sft_poetry.yaml")["model"]
    assert smoke["train"]["max_steps"] > 0


def test_embedding_param_groups():
    torch = pytest.importorskip("torch")
    from training.train import embedding_param_groups

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(10, 4)
            self.lora_A = torch.nn.Linear(4, 2, bias=True)
            self.lm_head = torch.nn.Linear(4, 10, bias=False)
            self.frozen = torch.nn.Linear(4, 4)
            self.frozen.requires_grad_(False)

    groups = embedding_param_groups(M(), 5e-5, 5e-6, 0.01)
    by_lr = {g["lr"]: g for g in groups if g["weight_decay"] == 0.0 and g["lr"] == 5e-6}
    assert len(by_lr[5e-6]["params"]) == 2                       # embed + head
    assert sum(len(g["params"]) for g in groups) == 4            # frozen layer excluded
