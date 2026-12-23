"""Download Urdu Rekhta ghazals from HuggingFace into the poetry JSONL schema."""

import importlib.util
import sys
from pathlib import Path
from typing import Iterator

from datasets import load_dataset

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
poet_to_slug = _poetry.poet_to_slug
form_from_title = _poetry.form_from_title

DATASET_NAME = "mahwizzzz/Urdu_Rekhta"
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "raw" / "poetry" / "rekhta_hf.jsonl"


def iter_poems() -> Iterator[dict[str, str]]:
    """Stream poetry records from the HuggingFace Rekhta dataset."""
    dataset = load_dataset(DATASET_NAME)
    for split in dataset:
        for row in dataset[split]:
            text = strip_poem(row["Poetry"])
            poet = poet_to_slug(row["Poet"])
            form = form_from_title(row["Poem_name"])
            if text and poet:
                yield to_poem_record(poet, text, form)


def main() -> None:
    """Download Rekhta HF ghazals to ``data/raw/poetry/rekhta_hf.jsonl``."""
    count = write_jsonl(OUTPUT_PATH, iter_poems())
    print(f"Wrote {count} records to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
