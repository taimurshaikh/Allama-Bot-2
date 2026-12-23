"""Download Iqbal's complete Urdu poetry (Kulliyat-e-Iqbal) from Hugging Face.

Source: https://huggingface.co/datasets/muneebable/Allama_Iqbal_Poetry-Kulliyat_e_qbal
(Bang-e-Dara, Bal-e-Jibril, Zarb-e-Kaleem, Armaghan-e-Hijaz, Urdu part).
Iqbal died in 1938, so the poems are public domain.

The file is one flat ``iqbal.txt`` with one misra per line and no explicit poem
boundaries. It opens with an index of first lines (indented with a leading
space). Poems are recovered heuristically:

- indented index lines are dropped;
- a blank line or a short title line (``<= TITLE_MAX_WORDS`` words) ends the
  current poem, and the title itself is dropped (titles are not part of the
  training text, matching the other poetry sources).

Untitled ghazals that follow one another (common in Bal-e-Jibril) stay merged
in one record. That is acceptable for unconditional causal-LM training.
"""

import importlib.util
import sys
from pathlib import Path
from typing import Iterable, Iterator

from huggingface_hub import hf_hub_download

_DATA_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_DATA_ROOT))

from common import write_jsonl

_poetry_spec = importlib.util.spec_from_file_location(
    "poetry_common", _DATA_ROOT / "poetry" / "common.py"
)
_poetry = importlib.util.module_from_spec(_poetry_spec)
_poetry_spec.loader.exec_module(_poetry)
to_poem_record = _poetry.to_poem_record

REPO_ID = "muneebable/Allama_Iqbal_Poetry-Kulliyat_e_qbal"
POET = "allama-iqbal"
TITLE_MAX_WORDS = 3
MIN_POEM_LINES = 2
OUTPUT_PATH = _DATA_ROOT / "raw" / "poetry" / "iqbal_kulliyat.jsonl"


def split_poems(lines: Iterable[str]) -> Iterator[str]:
    """Group flat misra lines into poems using blank and title lines."""
    current: list[str] = []
    for raw in lines:
        if raw.startswith(" "):  # index of first lines
            continue
        line = raw.strip()
        if not line or len(line.split()) <= TITLE_MAX_WORDS:
            if len(current) >= MIN_POEM_LINES:
                yield "\n".join(current)
            current = []
            continue
        current.append(line)
    if len(current) >= MIN_POEM_LINES:
        yield "\n".join(current)


def iter_poems(path: Path) -> Iterator[dict[str, str]]:
    """Stream poetry records from ``iqbal.txt``."""
    lines = path.read_text(encoding="utf-8").splitlines()
    for text in split_poems(lines):
        yield to_poem_record(POET, text, "unknown")


def main() -> None:
    """Download and save to ``data/raw/poetry/iqbal_kulliyat.jsonl``."""
    path = Path(hf_hub_download(REPO_ID, "iqbal.txt", repo_type="dataset"))
    count = write_jsonl(OUTPUT_PATH, iter_poems(path))
    print(f"Wrote {count} records to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
