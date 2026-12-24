"""YAML run configs with single inheritance and dotted CLI overrides.

A config may name a parent with ``extends: other.yaml`` (path relative to the
child). The child is deep-merged over the parent, so smoke-test configs only
list what they change. Overrides from the command line use dotted keys::

    python -m training.train --config configs/sft_poetry.yaml train.max_steps=20
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    """Return ``base`` with ``override`` merged in (dicts merge, others replace)."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Load a YAML config, resolving ``extends`` chains and CLI overrides."""
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("extends", None)
    if parent:
        cfg = deep_merge(load_config(path.parent / parent), cfg)
    for item in overrides or []:
        set_dotted(cfg, item)
    return cfg


def set_dotted(cfg: dict, assignment: str) -> None:
    """Apply ``a.b.c=value``; the value is parsed as YAML (so 1e-4, true, [1,2] work)."""
    if "=" not in assignment:
        raise ValueError(f"override must look like key=value, got {assignment!r}")
    key, raw = assignment.split("=", 1)
    parts = key.strip().split(".")
    node = cfg
    for part in parts[:-1]:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            raise ValueError(f"cannot set {key}: {part} is not a mapping")
    value = yaml.safe_load(raw)
    if isinstance(value, str):
        try:
            value = float(value)  # YAML 1.1 reads "2e-5" (no dot) as a string
        except ValueError:
            pass
    node[parts[-1]] = value


def get(cfg: dict, dotted: str, default: Any = None) -> Any:
    """Read a dotted key with a default."""
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node
