"""Retrieval over one filing's chunks."""

from pathlib import Path

from .bm25 import BM25Retriever, get_retriever, tokenize
from .common import DEFAULT_TOP_K, load_chunks


def retrieve(jsonl_path: str | Path, question: str, k: int = DEFAULT_TOP_K) -> list[dict]:
    """Top-k BM25 chunks from one filing's chunk file for a question."""
    return get_retriever(jsonl_path).search(question, k)


__all__ = [
    "DEFAULT_TOP_K",
    "BM25Retriever",
    "get_retriever",
    "load_chunks",
    "retrieve",
    "tokenize",
]
