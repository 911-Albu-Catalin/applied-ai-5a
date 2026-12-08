"""Pieces shared by every retriever: chunk loading and the default top-k."""

import json
from pathlib import Path

DEFAULT_TOP_K = 5


def load_chunks(jsonl_path: str | Path) -> list[dict]:
    """Read one chunk per line (needs at least chunk_id and text)."""
    chunks = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            chunk = json.loads(line)
            if "chunk_id" not in chunk or "text" not in chunk:
                raise ValueError(f"{jsonl_path}:{line_no}: chunk needs 'chunk_id' and 'text'")
            chunks.append(chunk)
    if not chunks:
        raise ValueError(f"{jsonl_path}: no chunks found")
    return chunks
