"""Download two standalone-couplet (sher) sets into the poetry JSONL schema.

- ``khurram_couplets``: https://huggingface.co/datasets/Khurram123/urdu-poetry-mega-corpus
  (42,639 couplets, 31 poets; JSONL with ``misra1``, ``misra2``, ``poet``).
- ``fizza_couplets``: https://github.com/Fizza-Rubab/Poet-Ghazal-Dataset
  (17,609 couplets, 15 poets; UTF-16 TSV ``text<TAB>label`` with the two
  misras joined by `` ; ``).

Both are Rekhta scrapes and overlap heavily with each other and with the
whole-poem sources; the poetry dedup stage removes couplets already present.
Each record is one couplet, two lines.
"""

import csv
import importlib.util
import io
import json
import subprocess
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
poet_to_slug = _poetry.poet_to_slug
to_poem_record = _poetry.to_poem_record

KHURRAM_REPO = "Khurram123/urdu-poetry-mega-corpus"
KHURRAM_FILE = "complete_urdu_poetry_dataset.jsonl"
# Khurram's Latin-named "Allama Iqbal" bucket (12,487 couplets) is almost all
# from Iqbal's Persian books (Asrar-e-Khudi etc.), not Urdu: only ~57 of its
# lines appear in the Urdu Kulliyat. Iqbal's Urdu poetry comes from
# download_iqbal_kulliyat.py instead.
KHURRAM_SKIP_POETS = {"Allama Iqbal"}
FIZZA_URL = "https://github.com/Fizza-Rubab/Poet-Ghazal-Dataset.git"
FIZZA_DIR = _DATA_ROOT / ".cache" / "fizza_couplets"
OUTPUT_DIR = _DATA_ROOT / "raw" / "poetry"


def couplet(misra1: str, misra2: str) -> str:
    """Join two misras into a two-line couplet, or ``""`` if either is empty."""
    a, b = misra1.strip(), misra2.strip()
    return f"{a}\n{b}" if a and b else ""


def iter_khurram() -> Iterator[dict[str, str]]:
    """Stream Khurram123 couplets."""
    path = Path(hf_hub_download(KHURRAM_REPO, KHURRAM_FILE, repo_type="dataset"))
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            text = couplet(row.get("misra1") or "", row.get("misra2") or "")
            poet = row.get("poet") or ""
            if poet in KHURRAM_SKIP_POETS or poet == "poet":  # "poet": stray header row
                continue
            if text:
                yield to_poem_record(poet_to_slug(poet), text, "sher")


def iter_fizza() -> Iterator[dict[str, str]]:
    """Clone (if needed) and stream Fizza-Rubab couplets."""
    if not FIZZA_DIR.exists():
        FIZZA_DIR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", FIZZA_URL, str(FIZZA_DIR)], check=True
        )
    raw = (FIZZA_DIR / "dataset.csv").read_bytes().decode("utf-16")
    for row in csv.DictReader(io.StringIO(raw), delimiter="\t"):
        parts = (row.get("text") or "").split(" ; ")
        if len(parts) != 2:
            continue
        text = couplet(*parts)
        if text:
            yield to_poem_record(poet_to_slug(row.get("label") or ""), text, "sher")


def main() -> None:
    """Write ``khurram_couplets.jsonl`` and ``fizza_couplets.jsonl``."""
    for name, rows in (("khurram_couplets", iter_khurram()), ("fizza_couplets", iter_fizza())):
        out = OUTPUT_DIR / f"{name}.jsonl"
        count = write_jsonl(out, rows)
        print(f"Wrote {count} records to {out}")


if __name__ == "__main__":
    main()
