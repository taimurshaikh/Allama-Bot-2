"""Download Rekhta ghazals from GitHub into the poetry JSONL schema.

Reads Urdu text files from ``dataset.zip`` in the urdu_ghazals_rekhta repo.
Each file is one ghazal; ``poet`` is the author directory slug.
"""

import importlib.util
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Iterator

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
form_from_title = _poetry.form_from_title

REPO_URL = "https://github.com/amir9ume/urdu_ghazals_rekhta.git"
REPO_DIR = _DATA_ROOT / ".cache" / "ghazals_rekhta"
ZIP_PATH = REPO_DIR / "dataset" / "dataset.zip"
OUTPUT_PATH = _DATA_ROOT / "raw" / "poetry" / "ghazals_rekhta.jsonl"


def ensure_repo(repo_dir: Path) -> None:
    """Clone the ghazals repository if it is not already cached locally."""
    if repo_dir.exists():
        return

    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", REPO_URL, str(repo_dir)],
        check=True,
    )


def iter_poems(zip_path: Path) -> Iterator[dict[str, str]]:
    """Stream poetry records from Urdu files inside dataset.zip."""
    with zipfile.ZipFile(zip_path, "r") as archive:
        for name in sorted(archive.namelist()):
            parts = name.split("/")
            if len(parts) < 4 or parts[0] != "dataset" or parts[2] != "ur":
                continue
            if name.endswith("/"):
                continue

            poet = parts[1]
            form = form_from_title(parts[-1])
            raw = archive.read(name).decode("utf-8")
            text = strip_poem(raw)
            if text:
                yield to_poem_record(poet, text, form)


def main() -> None:
    """Clone repo (if needed) and save ghazals to ``data/raw/poetry/ghazals_rekhta.jsonl``."""
    ensure_repo(REPO_DIR)
    count = write_jsonl(OUTPUT_PATH, iter_poems(ZIP_PATH))
    print(f"Wrote {count} records to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
