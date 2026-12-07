"""BM25 keyword search over one filing's chunks."""

import re
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi

from .common import DEFAULT_TOP_K, load_chunks

_THOUSANDS_SEP = re.compile(r"(?<=\d),(?=\d{3}\b)")
_TOKEN = re.compile(r"[a-z0-9]+(?:\.\d+)?")


def tokenize(text: str) -> list[str]:
    """Lowercase and split into word/number tokens.

    Numbers and period words ("2026", "three", "nine") are kept, because they
    separate otherwise identical rows. "10,029" becomes "10029", "3.03" stays whole.
    """
    text = _THOUSANDS_SEP.sub("", text.lower())
    return _TOKEN.findall(text)


class BM25Retriever:
    """BM25 index for one filing. Build once, then call search() per question."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        # position i in the index <-> self.chunk_ids[i]
        self.chunk_ids = [c["chunk_id"] for c in chunks]
        # index section + text; the section heading often names the segment or table
        corpus = [tokenize(f"{c.get('section', '')} {c['text']}") for c in chunks]
        self.bm25 = BM25Okapi(corpus)

    @classmethod
    def from_jsonl(cls, jsonl_path: str | Path) -> "BM25Retriever":
        return cls(load_chunks(jsonl_path))

    def search(self, question: str, k: int = DEFAULT_TOP_K) -> list[dict]:
        """Return the top-k chunks as dicts with rank, chunk_id, score and original text."""
        scores = self.bm25.get_scores(tokenize(question))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [
            {
                "rank": rank,
                "chunk_id": self.chunk_ids[i],
                "score": float(scores[i]),
                "text": self.chunks[i]["text"],
            }
            for rank, i in enumerate(order, 1)
        ]


@lru_cache(maxsize=32)
def _retriever_for(resolved_path: str) -> BM25Retriever:
    return BM25Retriever.from_jsonl(resolved_path)


def get_retriever(jsonl_path: str | Path) -> BM25Retriever:
    """Index for this filing, built the first time it is asked for and reused afterwards."""
    return _retriever_for(str(Path(jsonl_path).resolve()))
