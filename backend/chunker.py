from __future__ import annotations

import json
from pathlib import Path

import tiktoken

DATA_DIR = Path("data")
INPUT_FILE = DATA_DIR / "processed" / "clean_pages.json"
OUTPUT_FILE = DATA_DIR / "processed" / "chunks.json"
CHUNK_TOKENS = 350
OVERLAP_TOKENS = 80


def _get_encoder(model_name: str = "gpt-4o-mini"):
    try:
        return tiktoken.encoding_for_model(model_name)
    except Exception:
        return tiktoken.get_encoding("cl100k_base")


def _chunk_tokens(tokens: list[int], chunk_size: int, overlap: int) -> list[list[int]]:
    if chunk_size <= 0:
        return []
    step = max(1, chunk_size - overlap)
    chunks = []
    for start in range(0, len(tokens), step):
        chunk = tokens[start : start + chunk_size]
        if not chunk:
            continue
        chunks.append(chunk)
        if start + chunk_size >= len(tokens):
            break
    return chunks


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Missing {INPUT_FILE}")

    pages = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
    encoder = _get_encoder()
    chunks: list[dict] = []

    for page in pages:
        content = (page.get("content") or "").strip()
        if not content:
            continue
        tokens = encoder.encode(content)
        token_chunks = _chunk_tokens(tokens, CHUNK_TOKENS, OVERLAP_TOKENS)
        for idx, token_chunk in enumerate(token_chunks, start=1):
            text = encoder.decode(token_chunk)
            chunks.append(
                {
                    "chunk_id": f"page{page.get('page_no')}_chunk{idx}",
                    "page_no": page.get("page_no"),
                    "url": page.get("url", ""),
                    "title": page.get("title", ""),
                    "text": text.strip(),
                }
            )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(chunks, ensure_ascii=True, indent=2), encoding="utf-8")
    print(f"Wrote {len(chunks)} chunks to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
