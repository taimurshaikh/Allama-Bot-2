"""Download Makhzan corpus and export to the unified JSONL schema."""

import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

SOURCE = "makhzan"
CATEGORY = "general"
REPO_URL = "https://github.com/zeerakahmed/makhzan.git"
REPO_DIR = Path(__file__).resolve().parents[1] / ".cache" / "makhzan"
TEXT_DIR = REPO_DIR / "text"
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "raw" / "ur" / "makhzan.jsonl"

BLOCK_TAGS = frozenset({"p", "P", "heading", "blockquote", "verse", "list", "table", "h6"})


def to_record(text: str) -> dict[str, str]:
    """Map document text to the unified corpus schema."""
    return {"source": SOURCE, "text": text, "category": CATEGORY}


def extract_text(element: ET.Element) -> str:
    """Collect all text from an element and its descendants."""
    return "".join(element.itertext()).strip()


def parse_section(section: ET.Element) -> str:
    """Join block-level children of a section into one text block."""
    blocks: list[str] = []
    for child in section:
        if child.tag not in BLOCK_TAGS:
            continue
        text = extract_text(child)
        if text:
            blocks.append(text)
    return "\n\n".join(blocks)


def parse_document(xml_path: Path) -> str | None:
    """Extract body text from a Makhzan XML document."""
    root = ET.parse(xml_path).getroot()
    body = root.find("body")
    if body is None:
        return None

    sections: list[str] = []
    for section in body.findall("section"):
        text = parse_section(section)
        if text:
            sections.append(text)

    if not sections:
        return None

    return "\n\n".join(sections)


def ensure_repo(repo_dir: Path) -> None:
    """Clone the Makhzan repository if it is not already cached locally."""
    if repo_dir.exists():
        return

    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", REPO_URL, str(repo_dir)],
        check=True,
    )


def export_jsonl(text_dir: Path, output_path: Path) -> int:
    """Parse all Makhzan XML files and write unified JSONL. Returns row count."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    with output_path.open("w", encoding="utf-8") as f:
        for xml_path in sorted(text_dir.glob("*.xml")):
            text = parse_document(xml_path)
            if not text:
                continue
            f.write(json.dumps(to_record(text), ensure_ascii=False) + "\n")
            count += 1

    return count


def main() -> None:
    """Clone Makhzan (if needed) and save as unified JSONL."""
    ensure_repo(REPO_DIR)
    count = export_jsonl(TEXT_DIR, OUTPUT_PATH)
    print(f"Wrote {count} records to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
