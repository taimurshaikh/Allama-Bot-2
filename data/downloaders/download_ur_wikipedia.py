"""Download Urdu Wikipedia and export to the unified JSONL corpus schema."""

import json
from pathlib import Path

from datasets import load_dataset

SOURCE = "wikipedia"
CATEGORY = "general"
DATASET_NAME = "wikimedia/wikipedia"
DATASET_CONFIG = "20231101.ur"
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "raw" / "ur" / "wikipedia.jsonl"


def to_record(text: str) -> dict[str, str]:
    """Map raw article text to the unified corpus schema."""
    return {"source": SOURCE, "text": text, "category": CATEGORY}


def export_jsonl(output_path: Path) -> int:
    """Load Wikipedia and write one JSON object per line. Returns row count."""
    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    with output_path.open("w", encoding="utf-8") as f:
        for split in dataset:
            for row in dataset[split]:
                text = row["text"].strip()
                if not text:
                    continue
                f.write(json.dumps(to_record(text), ensure_ascii=False) + "\n")
                count += 1

    return count


def main() -> None:
    """Download Urdu Wikipedia and save as unified JSONL."""
    count = export_jsonl(OUTPUT_PATH)
    print(f"Wrote {count} records to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
