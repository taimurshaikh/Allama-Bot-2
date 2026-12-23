"""Typed configuration for the cleaning pipeline.

A single ``pipeline.yaml`` drives every stage. This module parses it into frozen
dataclasses and exposes per-source resolution helpers so each stage reads the
same policy without re-implementing the lookup logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "pipeline.yaml"

# Policy values for the clean stage.
POLICY_DROP = "drop"
# Split / pool names reused across stages.
POETRY_POOL = "poetry"


@dataclass(frozen=True)
class NormalizeConfig:
    """Switches for Urdu text normalization (see normalize_text.py)."""

    unicode_form: str = "NFC"
    canonicalize_urdu_letters: bool = True
    strip_tatweel: bool = True
    strip_diacritics: str = "general"  # general | none | all
    normalize_digits: str = "urdu"  # urdu | ascii | keep
    normalize_punctuation: bool = True
    strip_urls: bool = True
    strip_zero_width: bool = True
    collapse_whitespace: bool = True


@dataclass(frozen=True)
class FilterConfig:
    """Thresholds for the quality filters (see filters.py)."""

    min_words: int = 5
    min_chars: int = 20
    max_symbol_to_word_ratio: float = 0.10
    max_digit_ratio: float = 0.30
    min_urdu_char_ratio: float = 0.70
    max_dup_line_frac: float = 0.30
    max_dup_5gram_char_frac: float = 0.20
    min_mean_word_len: float = 2.0
    max_mean_word_len: float = 25.0

    def with_overrides(self, overrides: dict[str, Any]) -> "FilterConfig":
        """Return a copy patched with per-source overrides."""
        return replace(self, **overrides) if overrides else self


@dataclass(frozen=True)
class NearDedupConfig:
    """MinHash/LSH near-duplicate settings."""

    enabled: bool = True
    shingle_size: int = 5
    num_perm: int = 128
    jaccard_threshold: float = 0.85
    keep: str = "longest"  # longest | first
    # Sources already MinHash-deduplicated upstream (e.g. FineWeb-2): exact
    # dedup only, which keeps the in-memory LSH index small.
    skip_sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class PoetryLineDedupConfig:
    """Line-level (misra) dedup for the poetry split.

    Catches the same sher appearing as a standalone couplet in one source and
    inside a whole poem in another, which document-level dedup cannot see.
    """

    enabled: bool = True
    min_words: int = 3          # shorter lines are ignored (too generic)
    max_seen_frac: float = 0.5  # drop a record if >= this fraction of its lines were seen


@dataclass(frozen=True)
class DedupConfig:
    """Exact and near-duplicate removal settings."""

    exact: bool = True
    near: NearDedupConfig = field(default_factory=NearDedupConfig)
    poetry_lines: PoetryLineDedupConfig = field(default_factory=PoetryLineDedupConfig)


@dataclass(frozen=True)
class SourcePolicy:
    """Per-source policy resolved from the ``sources`` table."""

    name: str
    policy: str = "keep_all"  # keep_all | cap | drop
    pool: str = ""
    lang: str = "ur"  # ur | en
    overrides: dict[str, Any] = field(default_factory=dict)

    @property
    def dropped(self) -> bool:
        return self.policy == POLICY_DROP


@dataclass(frozen=True)
class BlendConfig:
    """Token budget and pool ratios for the blend stage."""

    target_general_tokens: int = 150_000_000
    english_fraction: float = 0.10
    reservoir_per_source: int = 400_000
    ratios: dict[str, float] = field(
        default_factory=lambda: {"wikipedia": 0.30, "makhzan": 0.15, "web": 0.55}
    )
    web_subcaps: dict[str, float] = field(default_factory=dict)

    @property
    def urdu_tokens(self) -> int:
        """Token budget for the Urdu portion (total minus English replay)."""
        return round(self.target_general_tokens * (1.0 - self.english_fraction))

    @property
    def english_tokens(self) -> int:
        """Token budget for the English replay portion."""
        return round(self.target_general_tokens * self.english_fraction)


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level pipeline configuration."""

    seed: int
    tokenizer: str
    normalize: NormalizeConfig
    filters: FilterConfig
    poetry_filters: FilterConfig
    dedup: DedupConfig
    sources: dict[str, SourcePolicy]
    blend: BlendConfig

    def policy_for(self, source: str) -> SourcePolicy:
        """Return the policy for a source, defaulting to keep_all/Urdu."""
        return self.sources.get(source, SourcePolicy(name=source))

    def filters_for(self, source: str) -> FilterConfig:
        """Return base filters patched with the source's overrides."""
        return self.filters.with_overrides(self.policy_for(source).overrides)


def _filter_with(base: FilterConfig, raw: dict[str, Any]) -> FilterConfig:
    """Build a FilterConfig from a dict, falling back to ``base`` defaults."""
    merged = {**base.__dict__, **(raw or {})}
    return FilterConfig(**merged)


def load_config(path: Path | None = None) -> PipelineConfig:
    """Load and parse the pipeline configuration from YAML.

    Args:
        path: Path to the YAML config. Defaults to ``pipeline.yaml`` next to
            this module.

    Returns:
        A fully parsed :class:`PipelineConfig`.
    """
    path = path or DEFAULT_CONFIG_PATH
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))

    normalize = NormalizeConfig(**raw.get("normalize", {}))
    base_filters = FilterConfig(**raw.get("filters", {}))
    poetry_filters = _filter_with(base_filters, raw.get("poetry_filters", {}))

    near_raw = dict(raw.get("dedup", {}).get("near", {}))
    near_raw["skip_sources"] = tuple(near_raw.get("skip_sources", ()))
    dedup = DedupConfig(
        exact=raw.get("dedup", {}).get("exact", True),
        near=NearDedupConfig(**near_raw),
        poetry_lines=PoetryLineDedupConfig(**raw.get("dedup", {}).get("poetry_lines", {})),
    )

    sources = {
        name: SourcePolicy(name=name, **spec)
        for name, spec in raw.get("sources", {}).items()
    }

    blend = BlendConfig(**raw.get("blend", {}))

    return PipelineConfig(
        seed=raw.get("seed", 13),
        tokenizer=raw["tokenizer"],
        normalize=normalize,
        filters=base_filters,
        poetry_filters=poetry_filters,
        dedup=dedup,
        sources=sources,
        blend=blend,
    )
