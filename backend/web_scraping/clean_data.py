from __future__ import annotations

import json
import re
from pathlib import Path


# ðŸ”¹ Input scraped file
SCRAPED_FILE = Path("backend/web_scraping/extracted_website_data.txt")

# ðŸ”¹ Output cleaned JSON
OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "clean_pages.json"
SPAM_MARKERS = {
    "buah4d",
    "slot gacor",
    "togel online",
    "freechip",
    "situs slot",
    "casino",
}
NOISE_LINE_PATTERNS = [
    r"^\s*copyright\s+\d{4}.*$",
    r"^\s*all rights reserved\.?\s*$",
]


def clean_text(text: str) -> str:
    """Normalize whitespace and remove obvious injected spam/noise."""
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        lower = stripped.lower()
        if any(marker in lower for marker in SPAM_MARKERS):
            continue
        if any(re.search(pattern, lower) for pattern in NOISE_LINE_PATTERNS):
            continue
        lines.append(stripped)

    text = " ".join(lines)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def parse_scraped_file(raw_text: str) -> list[dict]:
    """
    Parse format:
    === PAGE 1 ===
    URL:
    TITLE:
    CONTENT:
    """

    pages = []

    # Split by PAGE markers
    parts = re.split(r"=== PAGE (\d+) ===", raw_text)

    # parts structure:
    # [header_text, page_no, page_content, page_no, page_content, ...]

    for i in range(1, len(parts), 2):
        page_no = parts[i].strip()
        content_block = parts[i + 1]

        url_match = re.search(r"URL:\s*(.*)", content_block)
        title_match = re.search(r"TITLE:\s*(.*)", content_block)
        content_match = re.search(r"CONTENT:\s*([\s\S]+)", content_block)

        url = url_match.group(1).strip() if url_match else ""
        title = title_match.group(1).strip() if title_match else ""
        content = content_match.group(1).strip() if content_match else ""

        pages.append(
            {
                "page_no": int(page_no),
                "url": url,
                "title": title,
                "content": clean_text(content),
            }
        )

    return pages


def main() -> None:
    if not SCRAPED_FILE.exists():
        raise FileNotFoundError(f"Missing scraped file: {SCRAPED_FILE}")

    raw_text = SCRAPED_FILE.read_text(encoding="utf-8", errors="ignore")

    pages = parse_scraped_file(raw_text)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(
        json.dumps(pages, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Wrote {len(pages)} pages to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
