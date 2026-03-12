from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import List
import sys
import argparse

import faiss
import numpy as np
import requests
import tiktoken

try:
    from config import settings
except ModuleNotFoundError:
    # Allow running this file directly: `python backend/vector_store.py`
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from config import settings


DATA_DIR = Path("data")
DEFAULT_CHUNKS_FILE = DATA_DIR / "processed" / "chunks.json"
DEFAULT_INDEX_PATH = DATA_DIR / "vector" / "index.faiss"
DEFAULT_METADATA_PATH = DATA_DIR / "vector" / "metadata.pkl"


class VectorStore:
    def __init__(
        self,
        index_path: Path | str = DEFAULT_INDEX_PATH,
        metadata_path: Path | str = DEFAULT_METADATA_PATH,
    ) -> None:
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)
        self.index: faiss.Index | None = None
        self.metadata: List[dict] = []

    # ✅ Batched embedding to avoid 300k token limit
    def _embed(self, texts: List[str]) -> np.ndarray:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {settings.OPENAI_API_KEY}",
        }

        # Keep request payload safely below embeddings context limit.
        max_tokens_per_request = 7000
        max_items_per_batch = 16
        try:
            encoder = tiktoken.encoding_for_model(settings.OPENAI_EMBED_MODEL)
        except Exception:
            encoder = tiktoken.get_encoding("cl100k_base")

        def split_batches(items: List[str]) -> List[List[str]]:
            batches: List[List[str]] = []
            current: List[str] = []
            token_total = 0

            for text in items:
                token_len = len(encoder.encode(text or ""))

                # Handle an unusually large single item safely.
                if token_len > max_tokens_per_request:
                    if current:
                        batches.append(current)
                        current = []
                        token_total = 0
                    batches.append([text])
                    continue

                would_exceed_tokens = token_total + token_len > max_tokens_per_request
                would_exceed_items = len(current) >= max_items_per_batch
                if current and (would_exceed_tokens or would_exceed_items):
                    batches.append(current)
                    current = [text]
                    token_total = token_len
                else:
                    current.append(text)
                    token_total += token_len

            if current:
                batches.append(current)
            return batches

        batches = split_batches(texts)
        all_embeddings = []
        embedded_count = 0

        for batch in batches:

            response = requests.post(
                "https://api.openai.com/v1/embeddings",
                headers=headers,
                json={
                    "model": settings.OPENAI_EMBED_MODEL,
                    "input": batch,
                },
                timeout=settings.LLM_TIMEOUT_SECONDS,
            )

            if response.status_code >= 400:
                raise RuntimeError(
                    f"Embedding API error {response.status_code}: {response.text}"
                )

            data = response.json()
            batch_embeddings = [item["embedding"] for item in data["data"]]
            all_embeddings.extend(batch_embeddings)

            embedded_count += len(batch)
            print(f"Embedded {embedded_count} / {len(texts)}")

        return np.array(all_embeddings).astype("float32")

    # 🔹 Build FAISS index
    def build(self, chunks: List[dict]) -> None:
        texts = [c.get("text", "") for c in chunks]

        print("Generating embeddings from OpenAI...")
        embeddings = self._embed(texts)

        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.index_path))
        self.metadata_path.write_bytes(pickle.dumps(chunks))

        self.index = index
        self.metadata = chunks

        print("FAISS index built successfully.")

    # 🔹 Load existing index
    def load(self) -> None:
        if not self.index_path.exists() or not self.metadata_path.exists():
            raise FileNotFoundError("Vector index not found. Build it first.")

        self.index = faiss.read_index(str(self.index_path))
        self.metadata = pickle.loads(self.metadata_path.read_bytes())

    # 🔹 Search index
    def search(self, query: str, top_k: int = 5) -> List[dict]:
        if self.index is None or not self.metadata:
            self.load()

        query_embedding = self._embed([query])
        faiss.normalize_L2(query_embedding)

        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue

            item = dict(self.metadata[idx])
            item["score"] = float(score)
            results.append(item)

        results.sort(key=lambda x: x["score"], reverse=True)
        return results


def build_from_chunks(
    chunks_file: Path | str = DEFAULT_CHUNKS_FILE,
) -> None:
    chunks_file = Path(chunks_file)

    if not chunks_file.exists():
        raise FileNotFoundError(f"Missing {chunks_file}")

    chunks = json.loads(chunks_file.read_text(encoding="utf-8"))

    store = VectorStore()
    store.build(chunks)


def _confirm_rebuild(index_path: Path, metadata_path: Path) -> bool:
    existing = []
    if index_path.exists():
        existing.append(str(index_path))
    if metadata_path.exists():
        existing.append(str(metadata_path))

    if not existing:
        return True

    print("Existing vector files found:")
    for path in existing:
        print(f"- {path}")
    answer = input("Rebuild and overwrite these files? [y/N]: ").strip().lower()
    return answer in {"y", "yes"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build FAISS index from chunked JSON.")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip overwrite confirmation and rebuild immediately.",
    )
    args = parser.parse_args()

    if args.yes or _confirm_rebuild(DEFAULT_INDEX_PATH, DEFAULT_METADATA_PATH):
        build_from_chunks()
    else:
        print("Cancelled. No files were changed.")
