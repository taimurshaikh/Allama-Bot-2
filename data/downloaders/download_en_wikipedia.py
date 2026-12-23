"""Download a capped English Wikipedia sample for CPT replay.

A small slice of English is mixed back into continued pretraining to reduce
catastrophic forgetting of the base model's English ability. The blend stage
only needs ~15M tokens, so this streams ``wikimedia/wikipedia`` (config
``20231101.en``) and stops after a capped, shuffled sample instead of
downloading the full ~20 GB dump.

Output matches the unified general schema::

    {"source": "wikipedia_en", "text": "...", "category": "general"}
"""

import argparse
import json
from pathlib import Path

from datasets import load_dataset

SOURCE = "wikipedia_en"
CATEGORY = "general"
DATASET_NAME = "wikimedia/wikipedia"
DATASET_CONFIG = "20231101.en"
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "raw" / "ur" / "wikipedia_en.jsonl"

# ~60k articles comfortably exceeds the ~15M-token replay budget (the blend
# stage samples down from whatever lands here).
DEFAULT_MAX_ARTICLES = 60_000
SHUFFLE_BUFFER = 10_000
SEED = 13


def to_record(text: str) -> dict[str, str]:
    """Map raw article text to the unified corpus schema."""
    return {"source": SOURCE, "text": text, "category": CATEGORY}


def export_jsonl(output_path: Path, max_articles: int) -> int:
    """Stream a shuffled English Wikipedia sample to JSONL. Returns row count."""
    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG, split="train", streaming=True)
    dataset = dataset.shuffle(seed=SEED, buffer_size=SHUFFLE_BUFFER)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as f:
        for row in dataset:
            text = row["text"].strip()
            if not text:
                continue
            f.write(json.dumps(to_record(text), ensure_ascii=False) + "\n")
            count += 1
            if count >= max_articles:
                break
    return count


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-articles", type=int, default=DEFAULT_MAX_ARTICLES)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    return parser.parse_args()


def main() -> None:
    """Download the capped English Wikipedia sample as unified JSONL."""
    args = parse_args()
    count = export_jsonl(args.output, args.max_articles)
    print(f"Wrote {count} records to {args.output}")


if __name__ == "__main__":
    main()
