"""Download Rekhta ghazals, nazms and shers from the Pranjalya HF dataset.

Source: https://huggingface.co/datasets/Pranjalya/ghazals-nazms-shers-rekhta

The dataset ships one JSON file per (poet set, form). Each file maps a Rekhta
poet URL to either ``{poem_url: {"ur": ..., "hi": ..., "en": ..., "en-rm": ...}}``
(ghazals, nazms) or a list of such dicts (shers). Only the Urdu-script ``ur``
field is kept. The ``all_poets`` and ``top_poets`` files overlap only partly,
so both are read and merged on poem URL (or on text for shers).

Writes three poetry-schema files so tokens can be reported per form:

- ``data/raw/poetry/rekhta_pranjalya_ghazals.jsonl``
- ``data/raw/poetry/rekhta_pranjalya_nazms.jsonl``
- ``data/raw/poetry/rekhta_pranjalya_shers.jsonl``
"""

import importlib.util
import json
import sys
from pathlib import Path
from typing import Iterator

from huggingface_hub import hf_hub_download

_DATA_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_DATA_ROOT))

from common import write_jsonl

_poetry_spec = importlib.util.spec_from_file_location(
    "poetry_common", _DATA_ROOT / "poetry" / "common.py"
)
_poetry = importlib.util.module_from_spec(_poetry_spec)
_poetry_spec.loader.exec_module(_poetry)
strip_poem = _poetry.strip_poem
to_poem_record = _poetry.to_poem_record

REPO_ID = "Pranjalya/ghazals-nazms-shers-rekhta"
POET_SETS = ("all_poets", "top_poets")
FORMS = {"ghazals": "ghazal", "nazms": "nazm", "shers": "sher"}
OUTPUT_DIR = _DATA_ROOT / "raw" / "poetry"


def poet_from_url(url: str) -> str:
    """Return the poet slug from a Rekhta poet URL (``.../poets/mirza-ghalib``)."""
    return url.rstrip("/").rsplit("/", 1)[-1]


def _load(form_key: str, poet_set: str) -> dict:
    path = hf_hub_download(
        REPO_ID, f"rekhta_{poet_set}_{form_key}.json", repo_type="dataset"
    )
    return json.loads(Path(path).read_text(encoding="utf-8"))


def iter_items(data: dict) -> Iterator[tuple[str, str, str]]:
    """Yield ``(poet_slug, item_key, urdu_text)`` from one Pranjalya JSON file.

    ``item_key`` is the poem URL for ghazals/nazms and the Urdu text for shers.
    """
    for poet_url, items in data.items():
        poet = poet_from_url(poet_url)
        if isinstance(items, dict):
            pairs = items.items()
        else:
            pairs = ((None, item) for item in items)
        for key, item in pairs:
            text = strip_poem((item or {}).get("ur") or "")
            if text:
                yield poet, key or text, text


def iter_poems(form_key: str) -> Iterator[dict[str, str]]:
    """Stream merged, URL-deduplicated records for one form."""
    seen: set[str] = set()
    for poet_set in POET_SETS:
        for poet, key, text in iter_items(_load(form_key, poet_set)):
            if key in seen:
                continue
            seen.add(key)
            yield to_poem_record(poet, text, FORMS[form_key])


def main() -> None:
    """Download all three forms to ``data/raw/poetry/rekhta_pranjalya_*.jsonl``."""
    for form_key in FORMS:
        out = OUTPUT_DIR / f"rekhta_pranjalya_{form_key}.jsonl"
        count = write_jsonl(out, iter_poems(form_key))
        print(f"Wrote {count} records to {out}")


if __name__ == "__main__":
    main()
